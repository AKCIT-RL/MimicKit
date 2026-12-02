"""Dribble task of the soccer env (docs/t1/48 F3 passo 4). Methods moved verbatim from task_soccer_env.py (self -> env); the env keeps thin wrappers with the same names and signatures; state stays as env attributes (_drib_*).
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


class DribTask(Task):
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

    def _drib_active(self):
        env = self._env
        return env._drib_cmd_prob > 0.0 or env._drib_force is not None

    def _reset_drib_mode(self, env_ids):
        """Draw dribble episodes among the non-nav ones; the ball is placed near
        (or far with drib_far_prob, the chase stage) and a command is drawn."""
        env = self._env
        if (not env._drib_active() or len(env_ids) == 0):
            env._drib_mode[env_ids] = False
            env._cow_mode[env_ids] = False
            return
        if (env._drib_force is not None):
            drib = torch.full([len(env_ids)], bool(env._drib_force), device=env._device, dtype=torch.bool)
        else:
            drib = torch.rand([len(env_ids)], device=env._device) < env._drib_cmd_prob
        drib &= ~env._nav_mode[env_ids]
        env._drib_mode[env_ids] = drib
        drib_ids = env_ids[drib]
        if (len(drib_ids) > 0):
            far = torch.rand([len(drib_ids)], device=env._device) < env._drib_far_prob
            if (far.any()):
                env._reset_ball(drib_ids[far], near=False)
            if ((~far).any()):
                env._reset_ball(drib_ids[~far], near=True)
            env._resample_drib_cmd(drib_ids)
        env._cow_mode[env_ids] = False
        if (env._cow_active() and len(drib_ids) > 0):
            if (env._cow_force is not None):
                cow = torch.full([len(drib_ids)], bool(env._cow_force), device=env._device, dtype=torch.bool)
            else:
                cow = torch.rand([len(drib_ids)], device=env._device) < env._cow_prob
            cow_ids = drib_ids[cow]
            if (len(cow_ids) > 0):
                # cow episodes start with a still ball near the robot (phase 0)
                env._reset_ball(cow_ids, near=True)
                env._cow_mode[cow_ids] = True
                env._cow_spawn_any(cow_ids)
        return

    def _resample_drib_cmd(self, env_ids):
        env = self._env
        n = len(env_ids)
        if (env._drib_fixed_cmd is not None):
            cmd = torch.as_tensor(env._drib_fixed_cmd, device=env._device, dtype=torch.float)
            cmd = cmd.reshape(-1, 2).expand(n, 2).clone()
        else:
            cmd = dribble_util.sample_dribble_cmd(n, env._drib_speed_range,
                                                  np.deg2rad(env._drib_dir_max_deg),
                                                  env._drib_still_prob, env._device)
        env._drib_cmd[env_ids] = cmd
        if (env._drib_world_dir and env._drib_fixed_cmd is None):
            env._drib_spd[env_ids] = torch.linalg.norm(cmd, dim=-1)
            env._sample_drib_wp(env_ids)
            env._set_world_drib_cmd(env_ids)
        lo_t, hi_t = env._drib_resample_s
        env._drib_cmd_time[env_ids] = env._time_buf[env_ids] + lo_t \
            + (hi_t - lo_t) * torch.rand([n], device=env._device)
        return

    def _sample_drib_wp(self, ids):
        """Random waypoint inside the field (world frame), the BT stand-in of doc 36."""
        env = self._env
        n = len(ids)
        hx = 0.5 * env._field_length - env._drib_wp_margin
        hy = 0.5 * env._field_width - env._drib_wp_margin
        u = 2.0 * torch.rand([n, 2], device=env._device) - 1.0
        env._drib_wp[ids] = env._field_offset[ids] + u * torch.tensor([hx, hy], device=env._device)

    def _set_world_drib_cmd(self, ids):
        """Heading-frame ball-velocity command toward the waypoint: speed * R(-heading) * unit(wp - ball)."""
        env = self._env
        ball = env._get_ball_pos()[ids, 0:2]
        rel = env._drib_wp[ids] - ball
        reached = torch.linalg.norm(rel, dim=-1) < 0.7
        if (reached.any()):
            env._sample_drib_wp(ids[reached])
            rel = env._drib_wp[ids] - ball
        des = rel / torch.clamp(torch.linalg.norm(rel, dim=-1, keepdim=True), min=1.0e-6)
        rot = env._engine.get_root_rot(env._get_char_id())[ids]
        d3 = torch.cat([des, torch.zeros_like(des[:, 0:1])], dim=-1)
        v = torch_util.quat_rotate(torch_util.calc_heading_quat_inv(rot), d3)[:, 0:2]
        clip = float(np.deg2rad(env._drib_world_clip_deg))
        ang = torch.atan2(v[:, 1], v[:, 0]).clamp(-clip, clip)
        env._drib_cmd[ids] = env._drib_spd[ids].unsqueeze(-1) * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)

    def _update_drib_cmd(self):
        env = self._env
        if (env._drib_world_dir and env._drib_fixed_cmd is None):
            wm = env._drib_mode & ~env._cow_mode if env._cow2_stage > 0 else env._drib_mode
            ids = wm.nonzero(as_tuple=False).flatten()
            if (len(ids) > 0):
                env._set_world_drib_cmd(ids)
        due = torch.logical_and(env._drib_mode, env._time_buf >= env._drib_cmd_time)
        if (env._cow2_stage > 0):  # cow v2 envs keep the command set by the stage
            due &= ~env._cow_mode
        ids = due.nonzero(as_tuple=False).flatten()
        if (len(ids) > 0 and env._drib_fixed_cmd is None):
            env._resample_drib_cmd(ids)
        return

    def set_drib_mode(self, env_ids, on):
        """Mid-episode switch (evaluation / transitions): dribble keeps the ball where it is
        and draws a command; leaving it hands the ball to the kick task. Robot state is kept."""
        env = self._env
        if (len(env_ids) == 0):
            return
        env._drib_mode[env_ids] = bool(on)
        if (on):
            env._nav_mode[env_ids] = False
            env._resample_drib_cmd(env_ids)
        if (env._virtual_perception):
            env._reset_perception(env_ids)
        env._record_reset_prev_states(env_ids)
        return

    def _cache_drib_reward(self):
        """Dribble episodes: ball-velocity tracking (heading frame) when the ball is near,
        chase when it is far, penalty for letting it go; replaces the kick task reward."""
        env = self._env
        char_id = env._get_char_id()
        root_pos = env._engine.get_root_pos(char_id)
        root_rot = env._engine.get_root_rot(char_id)
        ball_pos = env._get_ball_pos()
        ball_vel = env._engine.get_root_vel(env._get_ball_id())
        heading_inv = torch_util.calc_heading_quat_inv(root_rot)
        v_ball_h = torch_util.quat_rotate(heading_inv, ball_vel)[:, 0:2]
        vel_r = dribble_util.compute_dribble_vel_reward(v_ball_h, env._drib_cmd, env._drib_vel_sigma)
        dist = torch.linalg.norm(ball_pos[:, 0:2] - root_pos[:, 0:2], dim=-1)
        near = dribble_util.compute_dribble_near_weight(dist, env._drib_near_dist, env._drib_far_dist)
        chase_r = soccer_util.compute_ball_chase_reward(
            root_pos, env._prev_root_pos, ball_pos, env._steer_stop_dist,
            env._steer_speed_max, env._engine.get_timestep(), env._ball_chase_vel_scale)
        dist_pen = dribble_util.compute_dribble_dist_penalty(dist, env._drib_free_dist, env._drib_max_dist)
        prog_r = dribble_util.compute_dribble_progress_reward(v_ball_h, env._drib_cmd, env._drib_prog_over_pen)
        r_vel = env._reward_drib_vel_w * near * vel_r + env._reward_drib_prog_w * near * prog_r
        moving_f = (torch.linalg.norm(env._drib_cmd, dim=-1) > 0.05).float()
        turn_ang = torch.atan2(env._drib_cmd[:, 1], env._drib_cmd[:, 0])
        if (env._drib_turn_sigma > 0.0):
            turn_r = torch.exp(-torch.square(turn_ang / env._drib_turn_sigma)) * moving_f
        else:
            turn_r = torch.cos(turn_ang) * moving_f
        r_vel = r_vel + env._reward_drib_turn_w * turn_r
        # yaw-rate toward the command: rewards turning the heading toward the ball-velocity command
        # (sign of the command angle), saturating at 1 rad/s; scaled by min(|angle|/0.3, 1).
        wz = env._engine.get_root_ang_vel(char_id)[:, 2]
        yaw_r = torch.tanh(wz * torch.sign(turn_ang)) * torch.clamp(torch.abs(turn_ang) / 0.3, max=1.0) * moving_f
        r_vel = r_vel + env._reward_drib_yaw_w * yaw_r
        r_chase = env._reward_drib_chase_w * (1.0 - near) * chase_r
        r_dist = env._reward_drib_dist_w * dist_pen
        drib = env._drib_mode
        env._task_reward_buf[:] = torch.where(drib, r_vel + r_chase + r_dist, env._task_reward_buf)
        dm = drib.float()
        err = torch.linalg.norm(env._drib_cmd - v_ball_h, dim=-1)
        cmd_dir = torch.atan2(env._drib_cmd[:, 1], env._drib_cmd[:, 0])
        v_dir = torch.atan2(v_ball_h[:, 1], v_ball_h[:, 0])
        d_dir = torch.abs(torch.atan2(torch.sin(v_dir - cmd_dir), torch.cos(v_dir - cmd_dir)))
        moving = (torch.linalg.norm(env._drib_cmd, dim=-1) > 0.05).float()
        d = env._diag
        d.add_mean("drib_frac", dm)
        d.add_mean("reward_drib_vel", dm * r_vel)
        d.add_mean("drib_prog", dm * near * prog_r)
        d.add_mean("drib_turn_cos", dm * turn_r)
        d.add_mean("reward_drib_turn", dm * env._reward_drib_turn_w * turn_r)
        d.add_mean("reward_drib_yaw", dm * env._reward_drib_yaw_w * yaw_r)
        d.add_mean("reward_drib_chase", dm * r_chase)
        d.add_mean("reward_drib_dist", dm * r_dist)
        d.add_sum("drib_steps", dm)
        d.add_sum("drib_vel_err", dm * err)
        d.add_sum("drib_dir_err_deg", dm * moving * torch.rad2deg(d_dir))
        d.add_sum("drib_ball_dist", dm * dist)
        d.add_sum("drib_ball_lost", dm * (dist > env._drib_max_dist).float())
        return
