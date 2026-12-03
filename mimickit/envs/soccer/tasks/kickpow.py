"""Kick-power task helpers of the soccer env (docs/t1/48 F3 passo 5): bench start, power-target resample, active mask. Methods moved verbatim (self -> env); thin wrappers stay in the env; state stays on the env (_kick_pow_*). NOT moved: the kickpow reward/done branches inside _cache_task_reward/_cache_aux_reward/_update_done (mixed with kick, order-sensitive sums).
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


class KickPowTask(Task):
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

    def _kick_pow_bench_start(self, env_ids):
        """n9d: a kick_pow_bench_start_prob share of the power episodes starts as the spatial benchmark does
        (reset_to_spatial_benchmark + the ball draw of eval_kick_pow_lab), keeping p; the target is redrawn
        around the new ball. Runs inside _reset_envs right after _reset_ball."""
        env = self._env
        sel = env._kick_pow_on[env_ids] & \
            (torch.rand([env_ids.shape[0]], device=env._device) < env._kick_pow_bench_start_prob)
        ids = env_ids[sel]
        n = ids.shape[0]
        if (n == 0):
            return
        char_id = env._get_char_id()
        root_pos = env._init_root_pos.unsqueeze(0).repeat(n, 1)
        if (env._stand_start_root_z is not None):
            root_pos[:, 2] = env._stand_start_root_z
        root_pos[:, 0:2] = env._field_offset[ids]
        root_pos[:, 2] += env._ground_z(ids)
        root_rot = env._init_root_rot.unsqueeze(0).repeat(n, 1)
        init_dof = env._init_dof_pos if env._stand_start_dof_pos is None else env._stand_start_dof_pos
        zero_vel = torch.zeros([n, 3], device=env._device, dtype=torch.float)
        env._engine.set_root_pos(ids, char_id, root_pos)
        env._engine.set_root_rot(ids, char_id, root_rot)
        env._engine.set_root_vel(ids, char_id, zero_vel)
        env._engine.set_root_ang_vel(ids, char_id, zero_vel)
        env._engine.set_dof_pos(ids, char_id, init_dof.unsqueeze(0).repeat(n, 1))
        env._engine.set_dof_vel(ids, char_id, 0.0)
        env._engine.set_body_vel(ids, char_id, 0.0)
        env._engine.set_body_ang_vel(ids, char_id, 0.0)
        env._reset_char_rigid_body_state(ids)

        r = 0.5 + 2.0 * torch.rand([n], device=env._device)
        th = torch.deg2rad(-40.0 + 80.0 * torch.rand([n], device=env._device))
        ball_id = env._get_ball_id()
        ball_pos = torch.zeros([n, 3], device=env._device, dtype=torch.float)
        ball_pos[:, 0] = r * torch.cos(th) + env._field_offset[ids, 0]
        ball_pos[:, 1] = r * torch.sin(th) + env._field_offset[ids, 1]
        ball_pos[:, 2] = env._ball_radius + env._ground_z(ids)
        ball_rot = torch.zeros([n, 4], device=env._device, dtype=torch.float)
        ball_rot[:, 3] = 1.0
        env._engine.set_root_pos(ids, ball_id, ball_pos)
        env._engine.set_root_rot(ids, ball_id, ball_rot)
        env._engine.set_root_vel(ids, ball_id, zero_vel)
        env._engine.set_root_ang_vel(ids, ball_id, zero_vel)
        env._prev_ball_pos[ids] = ball_pos
        env._reset_kick_prev(ids, ball_pos)

        goal = env._goal_pos[ids]
        if (env._kick_tgt_ang_start_samples >= 0):
            prog = soccer_util.compute_curriculum_progress(
                env._get_schedule_samples(), env._kick_tgt_ang_start_samples, env._kick_tgt_ang_end_samples)
            amax = env._kick_tgt_ang_deg_start + prog * (env._kick_tgt_ang_deg - env._kick_tgt_ang_deg_start)
        else:
            amax = env._kick_tgt_ang_deg
        env._kick_tgt[ids] = soccer_util.sample_kick_target(
            ball_pos[:, 0:2], goal, env._kick_tgt_dist[0], env._kick_tgt_dist[1], float(np.deg2rad(amax)),
            env._field_length, env._field_width, env._field_offset[ids], env._ball_spawn_margin)
        return

    def _resample_kick_pow(self, env_ids, use):
        """Power p for the kick-target episodes (docs/t1/44): U(lo, 1), lo annealed from kick_pow_p_lo_start to
        kick_pow_p_lo by samples (top-down curriculum), or kick_pow_p_fixed for evaluation. Resets the event state."""
        env = self._env
        n = env_ids.shape[0]
        if (env._kick_pow_p_fixed >= 0.0):
            p = torch.full([n], env._kick_pow_p_fixed, device=env._device)
        else:
            lo = env._kick_pow_p_lo
            if (env._kick_pow_p_lo_start_samples >= 0):
                prog = soccer_util.compute_curriculum_progress(
                    env._get_schedule_samples(), env._kick_pow_p_lo_start_samples, env._kick_pow_p_lo_end_samples)
                lo = env._kick_pow_p_lo_start + prog * (env._kick_pow_p_lo - env._kick_pow_p_lo_start)
            if (env._kick_pow_adapt):
                # half of the draws on the frontier [lo, lo + win), the rest on [lo, 1]
                lo = env._kick_pow_adapt_lo
                hi = torch.where(torch.rand([n], device=env._device) < env._kick_pow_adapt_front_prob,
                                 torch.full([n], min(lo + env._kick_pow_adapt_win, env._kick_pow_p_hi), device=env._device),
                                 torch.full([n], env._kick_pow_p_hi, device=env._device))
                p = lo + (hi - lo) * torch.rand([n], device=env._device)
            else:
                p = lo + (env._kick_pow_p_hi - lo) * torch.rand([n], device=env._device)
        env._kick_pow_on[env_ids] = use
        env._kick_pow_p[env_ids] = torch.where(use, p, torch.zeros_like(p))
        env._kick_pow_n[env_ids] = -1
        env._kick_pow_peak[env_ids] = 0.0
        env._kick_pow_derr[env_ids] = 0.0
        env._kick_pow_paid[env_ids] = False
        env._kick_pow_paid_t[env_ids] = 0.0
        env._kick_pow_foot[env_ids] = -1
        env._gait_air_t[env_ids] = 0.0
        env._gait_apex[env_ids] = 0.0
        env._gait_lift_z[env_ids] = 1.0e3  # no lift-off height until the first grounded step: apex stays 0
        env._kick_pow_k[env_ids] = -1
        return

    def _kick_pow_active(self):
        env = self._env
        return torch.logical_and(env._kick_pow_on, ~env._nonkick_mode())
