"""Cow task (ball-control teacher) of the soccer env (docs/t1/48 F3 passo 4). Methods moved verbatim from task_soccer_env.py (self -> env); the env keeps thin wrappers with the same names and signatures; state stays as env attributes (_cow_*).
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


class CowTask(Task):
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

    def _cow_active(self):
        env = self._env
        return env._cow_prob > 0.0 or env._cow_force is not None

    def _cow_heading_dir(self, env_ids):
        env = self._env
        root_rot = env._engine.get_root_rot(env._get_char_id())[env_ids]
        fwd = torch_util.quat_rotate(torch_util.calc_heading_quat(root_rot),
                                     torch.tensor([1.0, 0.0, 0.0], device=env._device).expand(len(env_ids), 3))
        return fwd[:, 0:2]

    def _cow_spawn(self, env_ids):
        """(Re)start the cow scenario of env_ids around the current ball: new virtual opponent, phase 0."""
        env = self._env
        n = len(env_ids)
        ball = env._get_ball_pos()[env_ids, 0:2]
        root = env._engine.get_root_pos(env._get_char_id())[env_ids, 0:2]
        goal = env._goal_pos[env_ids]
        half_x = 0.5 * env._field_length - 0.3
        half_y = 0.5 * env._field_width - 0.3
        lo = torch.stack([-half_x + env._field_offset[env_ids, 0], -half_y + env._field_offset[env_ids, 1]], dim=-1)
        hi = torch.stack([half_x + env._field_offset[env_ids, 0], half_y + env._field_offset[env_ids, 1]], dim=-1)
        heading = env._cow_heading_dir(env_ids)
        opp = cow_util.sample_cow_opponent(ball, heading, goal, env._cow_d_range, np.deg2rad(env._cow_ang_deg),
                                           env._cow_goal_blend, lo, hi)
        env._cow_opp[env_ids] = opp
        env._cow_opp_vel[env_ids] = 0.0
        env._cow_est[env_ids] = opp
        env._cow_est_vel[env_ids] = 0.0
        env._cow_vis[env_ids] = 1.0
        env._cow_phase[env_ids] = cow_util.PH_CTRL
        env._cow_hold[env_ids] = 0.0
        env._cow_since[env_ids] = 0.0
        env._cow_min_bo[env_ids] = 10.0
        env._cow_min_ro[env_ids] = 10.0
        env._cow_axis[env_ids] = heading
        env._cow_goal0[env_ids] = torch.linalg.norm(goal - ball, dim=-1)
        env._cow_passed[env_ids] = False
        return

    def set_cow_mode(self, env_ids, on, reset_ball=False):
        """Mid-episode switch (evaluation / transitions). on: dribble+cow with a fresh opponent around the
        current ball (reset_ball=True also puts a still ball in front of the robot). off: hands the ball to kick."""
        env = self._env
        if (len(env_ids) == 0):
            return
        env._cow_mode[env_ids] = bool(on)
        env._drib_mode[env_ids] = bool(on)
        if (on):
            env._nav_mode[env_ids] = False
            if (reset_ball):
                env._reset_ball(env_ids, near=True)
            env._resample_drib_cmd(env_ids)
            env._cow_spawn_any(env_ids)
        if (env._virtual_perception):
            env._reset_perception(env_ids)
        env._record_reset_prev_states(env_ids)
        return

    def _compute_cow_obs_block(self, root_pos, root_rot, env_ids, privileged):
        """[N, 5] cow block for the steering slots: opponent estimate in the heading frame (true + vis=1 when privileged)."""
        env = self._env
        sel = (lambda t: t) if env_ids is None else (lambda t: t[env_ids])
        if (privileged):
            opp, vel, vis = sel(env._cow_opp), sel(env._cow_opp_vel), torch.ones_like(sel(env._cow_vis))
        else:
            opp, vel, vis = sel(env._cow_est), sel(env._cow_est_vel), sel(env._cow_vis)
        heading_inv = torch_util.calc_heading_quat_inv(root_rot)
        z = torch.zeros_like(opp[:, 0:1])
        rel = torch_util.quat_rotate(heading_inv, torch.cat([opp - root_pos[:, 0:2], z], dim=-1))[:, 0:2]
        vel_h = torch_util.quat_rotate(heading_inv, torch.cat([vel, z], dim=-1))[:, 0:2]
        return cow_util.compute_cow_obs(rel, vel_h, vis, env._cow_obs_scale)

    def _cow_spawn_any(self, env_ids):
        env = self._env
        if (env._cow2_stage > 0):
            env._cow2_spawn(env_ids)
        else:
            env._cow_spawn(env_ids)

    def _cow_ball_friction(self, cow):
        """Rolling resistance: constant deceleration of the cow balls' planar speed. Returns the [N, 2] velocity."""
        env = self._env
        _bid = env._get_ball_id()
        _v3 = env._engine.get_root_vel(_bid).clone()
        if (env._cow_ball_decel > 0.0):
            dt = env._engine.get_timestep()
            _sp = torch.linalg.norm(_v3[:, 0:2], dim=-1)
            _k = torch.clamp(1.0 - env._cow_ball_decel * dt / torch.clamp(_sp, min=1.0e-6), min=0.0)
            _ids = (cow & (_sp > 0.02)).nonzero(as_tuple=False).flatten()
            if (_ids.numel() > 0):
                _v3[_ids, 0:2] = _v3[_ids, 0:2] * _k[_ids].unsqueeze(-1)
                env._engine.set_root_vel(_ids, _bid, _v3[_ids])
        return _v3[:, 0:2]

    def _update_cow(self):
        """One tick of the cow episodes: phase machine, rewards (replace the task reward), respawn on
        success/failure (the episode goes on), opponent estimate (noise/dropout)."""
        env = self._env
        char_id = env._get_char_id()
        dt = env._engine.get_timestep()
        root = env._engine.get_root_pos(char_id)[:, 0:2]
        ball = env._get_ball_pos()[:, 0:2]
        vel = env._engine.get_root_vel(env._get_ball_id())[:, 0:2]
        cow = env._cow_mode
        cf = cow.float()
        if (env._cow_ball_decel > 0.0):  # rolling resistance: constant deceleration of the ball's horizontal speed
            _bid = env._get_ball_id()
            _v3 = env._engine.get_root_vel(_bid).clone()
            _sp = torch.linalg.norm(_v3[:, 0:2], dim=-1)
            _k = torch.clamp(1.0 - env._cow_ball_decel * dt / torch.clamp(_sp, min=1.0e-6), min=0.0)
            _ids = (cow & (_sp > 0.02)).nonzero(as_tuple=False).flatten()
            if (_ids.numel() > 0):
                _v3[_ids, 0:2] = _v3[_ids, 0:2] * _k[_ids].unsqueeze(-1)
                env._engine.set_root_vel(_ids, _bid, _v3[_ids])
                vel = _v3[:, 0:2]
        p = env._cow_phase_p

        # reactive opponent (stage 4): after the touch it closes on the ball
        if (env._cow_opp_speed > 0.0):
            chase = torch.logical_and(cow, env._cow_phase == cow_util.PH_FLIGHT)
            u = ball - env._cow_opp
            u = u / torch.clamp(torch.linalg.norm(u, dim=-1, keepdim=True), min=1.0e-6)
            ov = torch.where(chase.unsqueeze(-1), u * env._cow_opp_speed, torch.zeros_like(u))
            env._cow_opp_vel[:] = ov
            env._cow_opp[:] = env._cow_opp + ov * dt

        old_phase = env._cow_phase.clone()
        old_since = env._cow_since.clone()
        (phase, hold, since, min_bo, min_ro, axis, ev) = cow_util.cow_phase_step(
            env._cow_phase, env._cow_hold, env._cow_since, env._cow_min_bo, env._cow_min_ro, env._cow_axis,
            ball, vel, root, env._cow_opp, dt, p)
        env._cow_phase[:] = torch.where(cow, phase, env._cow_phase)
        env._cow_hold[:] = torch.where(cow, hold, env._cow_hold)
        env._cow_since[:] = torch.where(cow, since, env._cow_since)
        env._cow_min_bo[:] = torch.where(cow, min_bo, env._cow_min_bo)
        env._cow_min_ro[:] = torch.where(cow, min_ro, env._cow_min_ro)
        env._cow_axis[:] = torch.where(cow.unsqueeze(-1), axis, env._cow_axis)
        ph = env._cow_phase
        gate, touch = ev["gate"] & cow, ev["touch"] & cow
        succ = ev["succ"] & cow
        fail_ball, fail_contact = ev["fail_ball"] & cow, ev["fail_contact"] & cow
        fail_lost, fail_time = ev["fail_lost"] & cow, ev["fail_time"] & cow
        fail = fail_ball | fail_contact | fail_lost | fail_time

        # rewards
        dist = torch.linalg.norm(ball - root, dim=-1)
        speed = torch.linalg.norm(vel, dim=-1)
        near = dribble_util.compute_dribble_near_weight(dist, env._drib_near_dist, env._drib_far_dist)
        ctrl = near * torch.exp(-torch.square(dist - env._cow_dstar) / env._cow_sigma_d) \
            * torch.exp(-torch.square(speed) / env._cow_sigma_v)
        ball3 = env._get_ball_pos()
        chase_r = soccer_util.compute_ball_chase_reward(
            env._engine.get_root_pos(char_id), env._prev_root_pos, ball3, env._steer_stop_dist,
            env._steer_speed_max, dt, env._ball_chase_vel_scale)
        touch_r = cow_util.compute_cow_touch_reward(ball, vel, env._cow_opp, env._cow_radius, env._cow_margin,
                                                    env._cow_v_target)
        clear = torch.clamp((cow_util.ball_pass_clearance(ball, vel, env._cow_opp) - env._cow_radius)
                            / max(env._cow_margin, 1.0e-6), 0.0, 1.0)
        goal_t = cow_util.compute_cow_goal_term(ball, vel, env._goal_pos, clear, env._cow_v_target)
        rec_r = torch.exp(-dist / env._cow_rec_sigma)
        in0 = (old_phase == cow_util.PH_CTRL) & ~gate
        in1 = (old_phase == cow_util.PH_TOUCH) | gate
        in2 = (old_phase == cow_util.PH_FLIGHT) | touch
        in1 = in1 & ~touch
        r_ctrl = env._reward_cow_ctrl_w * in0.float() * ctrl
        r_chase = env._reward_cow_chase_w * in0.float() * (1.0 - near) * chase_r
        t_win = (env._cow_since <= env._cow_touch_window_s + 1.0e-6) if env._cow_touch_window_s > 0.0 \
            else torch.ones_like(cow)
        _past_ok = ((ball - env._cow_opp) * env._cow_axis).sum(-1) > 0.0
        _g2 = _past_ok.float() if env._cow_ctrl2_past > 0.5 else torch.ones_like(ctrl)
        r_ctrl2 = env._reward_cow_ctrl2_w * in2.float() * _g2 * ctrl
        r_chase2 = env._reward_cow_chase2_w * in2.float() * (1.0 - near) * chase_r
        r_touch = env._reward_cow_touch_w * (in2 & t_win).float() * touch_r
        r_idle = -env._reward_cow_idle_w * in1.float()
        r_rec = env._reward_cow_rec_w * in2.float() * rec_r
        r_goal = env._reward_cow_goal_w * in2.float() * goal_t
        r_succ = env._reward_cow_succ_w * succ.float()
        r_fail = -env._reward_cow_fail_w * fail.float()
        fallen = env._engine.get_root_pos(char_id)[:, 2] < 0.45
        r_fall = -env._reward_cow_fall_w * fallen.float()
        r = r_ctrl + r_chase + r_chase2 + r_ctrl2 + r_touch + r_idle + r_rec + r_goal + r_succ + r_fail + r_fall
        env._task_reward_buf[:] = torch.where(cow, r, env._task_reward_buf)

        # diagnostics
        d = env._diag
        d.add_mean("cow_frac", cf)
        for name, val in (("ctrl", r_ctrl), ("chase", r_chase), ("chase2", r_chase2), ("ctrl2", r_ctrl2), ("touch", r_touch), ("idle", r_idle),
                          ("rec", r_rec), ("goal", r_goal), ("succ", r_succ), ("fail", r_fail), ("fall", r_fall)):
            d.add_mean("reward_cow_" + name, cf * val)
        d.add_sum("cow_steps", cf)
        d.add_sum("cow_gate", gate.float())
        d.add_sum("cow_gate_time", gate.float() * old_since)
        d.add_sum("cow_touch", touch.float())
        new_pass = ev["pass_ok"] & cow & ~env._cow_passed  # first pass_ok step of the scenario
        env._cow_passed |= new_pass
        d.add_sum("cow_pass", new_pass.float())
        d.add_sum("cow_succ", succ.float())
        d.add_sum("cow_fail_ball", fail_ball.float())
        d.add_sum("cow_fail_contact", fail_contact.float())
        d.add_sum("cow_fail_lost", fail_lost.float())
        d.add_sum("cow_fail_time", fail_time.float())
        d.add_sum("cow_fail_time_ctrl", (fail_time & (old_phase == cow_util.PH_CTRL)).float())
        side = cow_util.cow_side(env._cow_axis, ball, env._cow_opp)
        end2 = (succ | fail_ball | fail_contact) & (old_phase == cow_util.PH_FLIGHT)
        d.add_sum("cow_side_pos_succ", (end2 & succ & (side > 0)).float())
        d.add_sum("cow_side_pos_fail", (end2 & ~succ & (side > 0)).float())
        d.add_sum("cow_side_neg_succ", (end2 & succ & (side < 0)).float())
        d.add_sum("cow_side_neg_fail", (end2 & ~succ & (side < 0)).float())
        gain = env._cow_goal0 - torch.linalg.norm(env._goal_pos - ball, dim=-1)
        d.add_sum("cow_goal_gain_pos", (succ & (gain > 0)).float())
        d.add_sum("cow_goal_gain", succ.float() * gain)
        d.add_sum("cow_opp_dist", cf * torch.linalg.norm(env._cow_opp - ball, dim=-1))

        # respawn finished scenarios in place (episode continues)
        ids = (succ | fail).nonzero(as_tuple=False).flatten()
        if (len(ids) > 0):
            env._reset_ball(ids, near=True)
            env._cow_spawn(ids)
            if (env._virtual_perception):
                env._reset_perception(ids)
            env._record_reset_prev_states(ids)

        # opponent estimate for the actor: noise + dropout (hold last estimate, vis=0)
        n = len(cow)
        keep = torch.rand([n], device=env._device) >= env._cow_vis_dropout_p
        new_est = env._cow_opp + env._cow_obs_noise_pos * torch.randn_like(env._cow_opp)
        new_vel = env._cow_opp_vel + env._cow_obs_noise_vel * torch.randn_like(env._cow_opp_vel)
        env._cow_est[:] = torch.where(keep.unsqueeze(-1), new_est, env._cow_est)
        env._cow_est_vel[:] = torch.where(keep.unsqueeze(-1), new_vel, env._cow_est_vel)
        env._cow_vis[:] = keep.float()
        return
