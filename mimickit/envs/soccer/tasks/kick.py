"""Kick task helpers of the soccer env (docs/t1/48 F3 passo 5): foot strike / chapa geometry, aim gate, side factor, kick diag, prev-foot state, target resample, disc demo fetch. Methods moved verbatim (self -> env); the env keeps thin wrappers (same names/signatures); state stays on the env. NOT moved (mixed with other modes, order-sensitive sums): the kick branches inside _cache_task_reward / _cache_aux_reward / _update_done.
"""
import os
import numpy as np
import torch
import engines.engine as engine
import envs.base_env as base_env
import envs.diag_util as diag_util
import envs.smp_env as smp_env
import envs.soccer.cow2_util as cow2_util
import envs.soccer.cow_util as cow_util
import envs.soccer.dribble_util as dribble_util
import envs.soccer.percep_emulator as percep_emulator
import envs.soccer.soccer_util as soccer_util
import envs.steering.steering_disc as steering_disc
import envs.steering.steering_dr as steering_dr
import envs.steering.steering_reward as steering_reward
import envs.steering.steering_util as steering_util
import util.terrain_util as terrain_util
import util.torch_util as torch_util
from envs.soccer.tasks.base import Task


def _env_mod():
    import envs.soccer.task_soccer_env as m  # lazy: avoids a circular import
    return m


class KickTask(Task):
    def __init__(self, env):
        self._env = env

    def obs_block(self):
        return None

    def reset(self, env_ids):
        return None

    def done(self, *args, **kwargs):
        return None

    def diag(self, *args, **kwargs):
        return None

    def active_mask(self):
        return None

    def _foot_strike(self, foot_pos, foot_rot, ball_pos, heading):
        """(toe-face indicator, toe-out deg, medial) of the foot nearest the ball: the point of the foot collision box
        nearest the ball centre lies on the front (+x) face; foot yaw - root heading,
        outward positive (left foot +, right foot -), as kick_foot_profile.py measures the dataset; medial =
        max(cos(horizontal box centre -> ball, inner side axis), 0), inner side = -y on the left foot, +y on the right."""
        env = self._env
        if (getattr(env, "_foot_out_sign", None) is None):
            env._foot_out_sign = torch.tensor([1.0 if "left" in b else -1.0 for b in env._kick_feet_bodies],
                                               device=env._device)
            env._foot_box_c = torch.tensor(env._kick_foot_box_center, device=env._device, dtype=torch.float)
            env._foot_box_h = torch.tensor(env._kick_foot_box_half, device=env._device, dtype=torch.float)
        nearest = torch.linalg.norm(foot_pos - ball_pos.unsqueeze(1), dim=-1).argmin(dim=1)
        idx = torch.arange(nearest.shape[0], device=nearest.device)
        rot, pos = foot_rot[idx, nearest], foot_pos[idx, nearest]
        r = torch_util.quat_rotate(torch_util.quat_conjugate(rot), ball_pos - pos) - env._foot_box_c
        # contact point estimate = point of the box nearest the ball centre; its face as scripts/mujoco_soccer_eval.py
        # foot_face (argmax |p_i| / half_i): the top-front edge where the T1 pokes the ball counts as toe
        p = torch.maximum(torch.minimum(r, env._foot_box_h), -env._foot_box_h)
        ax = (torch.abs(p) / env._foot_box_h).argmax(dim=-1)
        toe = torch.logical_and(ax == 0, p[:, 0] > 0.0).float()
        axis = torch_util.quat_rotate(rot, torch.tensor([1.0, 0.0, 0.0], device=rot.device).expand(rot.shape[0], 3))
        dyaw = torch.atan2(axis[:, 1], axis[:, 0]) - heading
        dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))
        sign = env._foot_out_sign[nearest]
        medial = torch.clamp_min(-sign * r[:, 1] / torch.clamp(torch.linalg.norm(r[:, 0:2], dim=-1), min=1e-6), 0.0)
        return toe, torch.rad2deg(dyaw) * sign, medial

    def _store_prev_foot_state(self, env_ids):
        env = self._env
        char_id = env._get_char_id()
        pos = env._engine.get_body_pos(char_id)[:, env._foot_body_ids, :]
        rot = env._engine.get_body_rot(char_id)[:, env._foot_body_ids, :]
        vel = env._engine.get_body_vel(char_id)[:, env._foot_body_ids, 0:3]
        if (env._prev_foot_pos is None):
            env._prev_foot_pos = pos.clone()
            env._prev_foot_rot = rot.clone()
            env._prev_foot_vel = vel.clone()
        elif (env_ids is None):
            env._prev_foot_pos[:] = pos
            env._prev_foot_rot[:] = rot
            env._prev_foot_vel[:] = vel
        else:
            env._prev_foot_pos[env_ids] = pos[env_ids]
            env._prev_foot_rot[env_ids] = rot[env_ids]
            env._prev_foot_vel[env_ids] = 0.0
        return

    def _prev_foot_chapa(self, ball_pos):
        """(chapa score, |sin| foot velocity vs foot long axis, pitch deg) of the foot nearest the ball,
        all from the previous step's foot state."""
        env = self._env
        d = torch.linalg.norm(env._prev_foot_pos - ball_pos.unsqueeze(1), dim=-1)
        nearest = d.argmin(dim=1)
        idx = torch.arange(nearest.shape[0], device=nearest.device)
        rot = env._prev_foot_rot[idx, nearest]
        vel = env._prev_foot_vel[idx, nearest][:, 0:2]
        axis = torch_util.quat_rotate(rot, torch.tensor([1.0, 0.0, 0.0], device=rot.device).expand(rot.shape[0], 3))
        pitch = torch.rad2deg(torch.asin(torch.clamp(axis[:, 2], -1.0, 1.0)))
        ah = axis[:, 0:2] / torch.clamp(torch.linalg.norm(axis[:, 0:2], dim=-1, keepdim=True), min=1e-6)
        vh = vel / torch.clamp(torch.linalg.norm(vel, dim=-1, keepdim=True), min=1e-6)
        cos = torch.sum(ah * vh, dim=-1).abs().clamp(max=1.0)
        side = torch.sqrt(1.0 - cos * cos)
        excess = torch.clamp_min(torch.abs(pitch) - env._kick_pitch_tol_deg, 0.0)
        gate = torch.exp(-torch.square(excess / env._kick_pitch_sigma_deg))
        return side * gate, side, pitch

    def fetch_kick_disc_obs_demo(self, num_samples):
        """Disc obs of the dataset kick clips around the strike (doc 25 C(c))."""
        env = self._env
        if (env._kick_disc_ids is None):
            lib = env._motion_lib
            ids, peaks = [], []
            for m in range(lib.get_num_motions()):
                name = os.path.basename(lib.get_motion_file(m))
                if (name in env._kick_disc_peak_frames):
                    ids.append(m)
                    peaks.append(float(env._kick_disc_peak_frames[name]) / float(lib._motion_fps[m]))
            assert len(ids) == len(env._kick_disc_peak_frames), "kick_disc_peak_frames clips missing from the dataset"
            env._kick_disc_ids = torch.tensor(ids, device=env._device, dtype=torch.long)
            env._kick_disc_peaks = torch.tensor(peaks, device=env._device, dtype=torch.float)
        k = torch.randint(0, len(env._kick_disc_ids), [num_samples], device=env._device)
        motion_ids = env._kick_disc_ids[k]
        t = env._kick_disc_peaks[k] + (torch.rand(num_samples, device=env._device)
                                        * (env._kick_disc_pre_s + env._kick_disc_post_s) - env._kick_disc_pre_s)
        t = torch.minimum(torch.clamp_min(t, 0.0), env._motion_lib.get_motion_length(motion_ids))
        return env._compute_disc_obs_demo(motion_ids, t)

    def _nearest_foot_pitch_deg(self, ball_pos):
        """Pitch (deg) of the nearest foot's long (x) axis above the horizontal; negative = toe down."""
        env = self._env
        char_id = env._get_char_id()
        body_pos = env._engine.get_body_pos(char_id)[:, env._foot_body_ids, :]
        body_rot = env._engine.get_body_rot(char_id)[:, env._foot_body_ids, :]
        nearest = torch.linalg.norm(body_pos - ball_pos.unsqueeze(1), dim=-1).argmin(dim=1)
        idx = torch.arange(nearest.shape[0], device=nearest.device)
        rot = body_rot[idx, nearest]
        axis = torch_util.quat_rotate(rot, torch.tensor([1.0, 0.0, 0.0], device=rot.device).expand(rot.shape[0], 3))
        return torch.rad2deg(torch.asin(torch.clamp(axis[:, 2], -1.0, 1.0)))

    def _kick_aim_gate(self, ball_pos, ball_vel, ball_speed):
        """exp(-(excess / sigma)^2) of the ball launch direction outside the goal's angular half-width, in [0, 1]."""
        env = self._env
        to_goal = env._kick_tgt - ball_pos[:, 0:2]
        d_goal = torch.clamp(torch.linalg.norm(to_goal, dim=-1), min=1e-6)
        cos = torch.sum(ball_vel[:, 0:2] * to_goal, dim=-1) / (torch.clamp(ball_speed, min=1e-6) * d_goal)
        err = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
        half = torch.rad2deg(torch.atan(torch.clamp_min(torch.full_like(d_goal, 0.5 * env._goal_width - env._kick_aim_margin), 0.05) / d_goal))
        excess = torch.clamp_min(err - half, 0.0)
        return torch.exp(-torch.square(excess / env._kick_aim_sigma_deg))

    def _kick_side_factor(self, ball_pos, ball_vel, ball_speed):
        """|sin| of the angle between the nearest foot's horizontal x axis and the ball velocity, in [0, 1]."""
        env = self._env
        side, _ = env._nearest_foot_side(ball_pos, ball_vel[:, 0:2], ball_speed)
        return side

    def _nearest_foot_side(self, ball_pos, vec_xy, vec_speed):
        """(|sin| of the angle between the nearest foot's horizontal x axis and vec_xy, nearest foot index)."""
        env = self._env
        char_id = env._get_char_id()
        body_pos = env._engine.get_body_pos(char_id)[:, env._foot_body_ids, :]
        body_rot = env._engine.get_body_rot(char_id)[:, env._foot_body_ids, :]
        nearest = torch.linalg.norm(body_pos - ball_pos.unsqueeze(1), dim=-1).argmin(dim=1)
        idx = torch.arange(nearest.shape[0], device=nearest.device)
        rot = body_rot[idx, nearest]
        axis = torch_util.quat_rotate(rot, torch.tensor([1.0, 0.0, 0.0], device=rot.device).expand(rot.shape[0], 3))
        axis = axis[:, 0:2] / torch.clamp(torch.linalg.norm(axis[:, 0:2], dim=-1, keepdim=True), min=1e-6)
        launch = vec_xy / torch.clamp(vec_speed, min=1e-6).unsqueeze(-1)
        cos = torch.sum(axis * launch, dim=-1).abs().clamp(max=1.0)
        return torch.sqrt(1.0 - cos * cos), nearest

    def _min_foot_ball_dist(self, ball_pos):
        env = self._env
        body_pos = env._engine.get_body_pos(env._get_char_id())
        d = torch.linalg.norm(body_pos[:, env._foot_body_ids, :] - ball_pos.unsqueeze(1), dim=-1)
        return d.min(dim=1).values

    def _update_kick_diag(self, ball_pos, ball_vel, ball_speed, foot_d):
        """Per-episode peak ball speed, the ball direction at that peak (angle to the
        goal, deg) and the closest foot approach; summed at episode end."""
        env = self._env
        to_goal = env._kick_tgt[:, 0:2] - ball_pos[:, 0:2]
        cosang = torch.sum(ball_vel[:, 0:2] * to_goal, dim=-1) / (
            torch.clamp(ball_speed, min=1e-6) * torch.clamp(torch.linalg.norm(to_goal, dim=-1), min=1e-6))
        ang = torch.rad2deg(torch.acos(torch.clamp(cosang, -1.0, 1.0)))
        new_peak = ball_speed > env._ep_peak_ball_speed
        env._ep_peak_ball_angle[:] = torch.where(new_peak, ang, env._ep_peak_ball_angle)
        env._ep_peak_ball_speed[:] = torch.where(new_peak, ball_speed, env._ep_peak_ball_speed)
        env._ep_min_foot_dist[:] = torch.minimum(env._ep_min_foot_dist,
                                                  torch.minimum(env._prev_foot_ball_dist, foot_d))
        return

    def _reset_kick_prev(self, env_ids, ball_pos):
        env = self._env
        body_pos = env._engine.get_body_pos(env._get_char_id())[env_ids]
        d = torch.linalg.norm(body_pos[:, env._foot_body_ids, :] - ball_pos.unsqueeze(1), dim=-1)
        env._prev_foot_ball_dist[env_ids] = d.min(dim=1).values
        if (env._prev_foot_pos is not None):
            env._store_prev_foot_state(env_ids)
        env._prev_ball_speed[env_ids] = 0.0
        env._kick_pending_r[env_ids] = 0.0
        env._kick_pending_t[env_ids] = 0

    def _resample_kick_tgt(self, env_ids, ball_pos):
        """Per-episode kick target (docs/t1/43, P1a). With probability kick_tgt_prob the target is a point at
        distance U(d_lo, d_hi) from the ball, at an angle U(-A, A) around the ball->goal direction (A grows with
        the sample schedule from kick_tgt_ang_deg_start to kick_tgt_ang_deg), clamped into the field.
        Otherwise it is the goal centre, which is the pre-existing behaviour."""
        env = self._env
        goal = env._goal_pos[env_ids]
        env._kick_tgt[env_ids] = goal
        env._kick_tgt_on[env_ids] = False
        if (env._kick_tgt_prob <= 0.0):
            return
        n = env_ids.shape[0]
        use = torch.rand([n], device=env._device) < env._kick_tgt_prob
        if (env._kick_tgt_ang_start_samples >= 0):
            prog = soccer_util.compute_curriculum_progress(
                env._get_schedule_samples(), env._kick_tgt_ang_start_samples, env._kick_tgt_ang_end_samples)
            amax = env._kick_tgt_ang_deg_start + prog * (env._kick_tgt_ang_deg - env._kick_tgt_ang_deg_start)
        else:
            amax = env._kick_tgt_ang_deg
        tgt = soccer_util.sample_kick_target(ball_pos[:, 0:2], goal, env._kick_tgt_dist[0], env._kick_tgt_dist[1],
                                             float(np.deg2rad(amax)), env._field_length, env._field_width,
                                             env._field_offset[env_ids], env._ball_spawn_margin)
        env._kick_tgt[env_ids] = torch.where(use.unsqueeze(-1), tgt, goal)
        env._kick_tgt_on[env_ids] = use
        if (env._kick_pow_enable):
            env._resample_kick_pow(env_ids, use)
        return
