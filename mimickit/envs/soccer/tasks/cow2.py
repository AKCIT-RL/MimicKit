"""Cow2 task (pass-to-target teacher, incl. the area scenario success/rest/respawn) of the soccer env (docs/t1/48 F3 passo 4). Methods moved verbatim from task_soccer_env.py (self -> env); the env keeps thin wrappers with the same names and signatures; state stays as env attributes (_cow2_*). The static _cow2_event_diags stays in the env.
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


class Cow2Task(Task):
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

    def _cow2_spawn(self, env_ids, is_a=None):
        """Stage A scenario (doc 40 v2): ball at U[dist] m within +-ang of the heading, rolling at U[speed] in a
        random direction (0 = still); the dribble slot shows cow2_ctrl_cmd."""
        env = self._env
        n = len(env_ids)
        if (n == 0):
            return
        ball_id = env._get_ball_id()
        root = env._engine.get_root_pos(env._get_char_id())[env_ids, 0:2]
        heading = env._cow_heading_dir(env_ids)
        rel = cow2_util.sample_ring(n, env._cow2_ball_dist[0], env._cow2_ball_dist[1],
                                    float(np.deg2rad(env._cow2_ball_ang_deg)), env._device)
        pos = root + cow2_util.heading_to_world(rel, heading)
        half_x = 0.5 * env._field_length - 0.3
        half_y = 0.5 * env._field_width - 0.3
        off = env._field_offset[env_ids]
        pos = torch.stack([torch.clamp(pos[:, 0], off[:, 0] - half_x, off[:, 0] + half_x),
                           torch.clamp(pos[:, 1], off[:, 1] - half_y, off[:, 1] + half_y)], dim=-1)
        ball3 = env._get_ball_pos()[env_ids].clone()
        ball3[:, 0:2] = pos
        vel3 = torch.zeros([n, 3], device=env._device, dtype=torch.float)
        vel3[:, 0:2] = cow2_util.sample_ball_vel(n, env._cow2_ball_speed[0], env._cow2_ball_speed[1], env._device)
        if (env._cow2_stage == 3 and env._cow2_d_in_prob > 0.0):
            inc = torch.rand(n, device=env._device) < env._cow2_d_in_prob
            rel_in = cow2_util.sample_ring(n, env._cow2_d_in_dist[0], env._cow2_d_in_dist[1],
                                           float(np.deg2rad(env._cow2_d_in_ang_deg)), env._device)
            pos_in = root + cow2_util.heading_to_world(rel_in, heading)
            pos_in = torch.stack([torch.clamp(pos_in[:, 0], off[:, 0] - half_x, off[:, 0] + half_x),
                                  torch.clamp(pos_in[:, 1], off[:, 1] - half_y, off[:, 1] + half_y)], dim=-1)
            v_in = cow2_util.heading_to_world(cow2_util.sample_ball_vel_toward(
                rel_in, env._cow2_d_in_speed[0], env._cow2_d_in_speed[1],
                float(np.deg2rad(env._cow2_d_in_jit_deg)), env._device), heading)
            ball3[:, 0:2] = torch.where(inc.unsqueeze(-1), pos_in, ball3[:, 0:2])
            vel3[:, 0:2] = torch.where(inc.unsqueeze(-1), v_in, vel3[:, 0:2])
        env._engine.set_root_pos(env_ids, ball_id, ball3)
        env._engine.set_root_vel(env_ids, ball_id, vel3)
        env._engine.set_root_ang_vel(env_ids, ball_id, torch.zeros_like(vel3))
        env._prev_ball_pos[env_ids] = ball3
        env._reset_kick_prev(env_ids, ball3)
        env._drib_cmd[env_ids] = torch.tensor(env._cow2_ctrl_cmd, device=env._device, dtype=torch.float)
        env._cow2_prev_fd[env_ids] = 10.0
        env._cow2_prev_speed[env_ids] = torch.linalg.norm(vel3[:, 0:2], dim=-1)
        if (env._cow2_stage >= 2):
            if (is_a is not None):
                env._cow2_isA[env_ids] = is_a
            elif (env._cow2_mix_a > 0.0):
                env._cow2_isA[env_ids] = torch.rand(n, device=env._device) < env._cow2_mix_a
            b_ids = env_ids[~env._cow2_isA[env_ids]]
            if (len(b_ids) > 0):
                if (env._cow2_stage == 3):
                    env._cow2d_new(b_ids)
                else:
                    env._cow2_new_target(b_ids)
        env._cow2_phase[env_ids] = cow2_util.PH_SEEK
        env._cow2_hold[env_ids] = 0.0
        env._cow2_since[env_ids] = 0.0
        env._cow2_htime[env_ids] = 0.0
        env._cow2_cyc_clock[env_ids] = -1.0
        env._cow2_cyc_pend[env_ids] = False
        env._cow2_tdur[env_ids] = 0.0
        return

    def _cow2_cmd_decel(self):
        """Ball deceleration for the speed-calibrated P command (0 -> legacy |P - ball| / p_scale)."""
        env = self._env
        return float(env._cow_ball_decel) if env._cow2_p_cmd_speed else 0.0

    def _cow2_new_target(self, env_ids):
        """Stage B+: new P around the current ball (the ball is not moved), phase CTRL."""
        env = self._env
        ball = env._get_ball_pos()[env_ids, 0:2]
        heading = env._cow_heading_dir(env_ids)
        frame = heading
        if (env._cow2_p_approach):
            frame = cow2_util.approach_dir(env._engine.get_root_pos(env._get_char_id())[env_ids, 0:2], ball, heading)
        P, side = cow2_util.sample_target(ball, frame, env._cow2_p_fwd, env._cow2_p_lat,
                                          float(np.deg2rad(env._cow2_p_ang_deg)))
        rel = cow2_util.world_to_heading(P - ball, frame)
        env._cow2_pang[env_ids] = torch.atan2(rel[:, 1], rel[:, 0])
        off = env._field_offset[env_ids]
        hx = 0.5 * env._field_length - 0.5
        hy = 0.5 * env._field_width - 0.5
        P = torch.stack([torch.clamp(P[:, 0], off[:, 0] - hx, off[:, 0] + hx),
                         torch.clamp(P[:, 1], off[:, 1] - hy, off[:, 1] + hy)], dim=-1)
        env._cow2_T[env_ids] = P
        vT = torch.zeros_like(P[:, 0])
        if (env._cow2_pow_prob > 0.0 and env._cow2_pow_v[1] > 0.0):
            on = torch.rand_like(vT) < env._cow2_pow_prob
            vT = torch.where(on, env._cow2_pow_v[0] + (env._cow2_pow_v[1] - env._cow2_pow_v[0]) * torch.rand_like(vT), vT)
            u = P - ball
            u = u / torch.clamp(torch.linalg.norm(u, dim=-1, keepdim=True), min=1.0e-6)
            Pe = P + u * (vT * vT / (2.0 * float(env._cow_ball_decel))).unsqueeze(-1)
            Pe = torch.stack([torch.clamp(Pe[:, 0], off[:, 0] - hx, off[:, 0] + hx),
                              torch.clamp(Pe[:, 1], off[:, 1] - hy, off[:, 1] + hy)], dim=-1)
            # field clamp: keep the v_T the clamped point implies (along the ball->T line)
            vT = torch.sqrt(torch.clamp(2.0 * float(env._cow_ball_decel) * ((Pe - P) * u).sum(-1), min=0.0))
            env._diag.add_mean("cow2p_vT", vT)
            P = Pe
        env._cow2_vT[env_ids] = vT
        env._cow2_tmin[env_ids] = 1.0e6
        env._cow2_tspd[env_ids] = 0.0
        env._cow2_tdone[env_ids] = False
        env._cow2_P[env_ids] = P
        env._cow2_ball0[env_ids] = ball
        env._cow2_pside[env_ids] = side
        env._cow2_pred[env_ids] = ball
        env._cow2_touches[env_ids] = 0.0
        env._cow2_prev_pd[env_ids] = torch.linalg.norm(P - ball, dim=-1)
        env._cow2_phase[env_ids] = cow2_util.PH_CTRL
        env._cow2_since[env_ids] = 0.0
        env._cow2_htime[env_ids] = 0.0
        env._cow2_hold[env_ids] = 0.0
        if (env._cow2_pow_prob > 0.0):
            env._drib_cmd[env_ids] = cow2_util.target_cmd(ball, env._cow2_T[env_ids], heading, env._cow2_p_scale,
                                                           env._cow2_cmd_decel(), env._cow2_vT[env_ids].unsqueeze(-1))
        else:
            env._drib_cmd[env_ids] = cow2_util.target_cmd(ball, P, heading, env._cow2_p_scale, env._cow2_cmd_decel())
        return

    def _cow2d_new(self, env_ids):
        """Stage D scenario: still opponent ahead of the robot, region beside/behind it (ball already placed)."""
        env = self._env
        n = len(env_ids)
        root = env._engine.get_root_pos(env._get_char_id())[env_ids, 0:2]
        heading = env._cow_heading_dir(env_ids)
        opp_rel, reg_rel = cow2_util.sample_region(n, env._cow2_d_opp_fwd, env._cow2_d_opp_lat, env._cow2_d_reg_dist,
                                                   float(np.deg2rad(env._cow2_d_reg_ang_deg)), env._device)
        off = env._field_offset[env_ids]
        hx = 0.5 * env._field_length - 0.6
        hy = 0.5 * env._field_width - 0.6
        def clamp(p):
            return torch.stack([torch.clamp(p[:, 0], off[:, 0] - hx, off[:, 0] + hx),
                                torch.clamp(p[:, 1], off[:, 1] - hy, off[:, 1] + hy)], dim=-1)
        # a scenario that does not fit in the field along the heading (robot near a wall) is laid toward the field
        # centre instead: clamping it would squash opponent and region onto the robot (instant "success", smoke c2d01s)
        frame = heading
        R_raw = root + cow2_util.heading_to_world(reg_rel, heading)
        fits = ((R_raw[:, 0] - off[:, 0]).abs() <= hx) & ((R_raw[:, 1] - off[:, 1]).abs() <= hy)
        to_c = off - root
        to_c = to_c / torch.clamp(torch.linalg.norm(to_c, dim=-1, keepdim=True), min=1.0e-6)
        frame = torch.where(fits.unsqueeze(-1), heading, to_c)
        opp = clamp(root + cow2_util.heading_to_world(opp_rel, frame))
        R = clamp(root + cow2_util.heading_to_world(reg_rel, frame))
        if (env._cow2_d_min_ball_opp > 0.0):
            b0 = env._get_ball_pos()[env_ids, 0:2]
            dv = opp - b0
            dn = torch.linalg.norm(dv, dim=-1, keepdim=True)
            u = torch.where(dn > 1.0e-4, dv / torch.clamp(dn, min=1.0e-4), heading)
            opp = clamp(torch.where(dn < env._cow2_d_min_ball_opp, b0 + u * env._cow2_d_min_ball_opp, opp))
        env._diag.add_sum("cow2d_spawn_n", torch.ones_like(fits, dtype=torch.float))
        env._diag.add_sum("cow2d_spawn_center", (~fits).float())
        ball = env._get_ball_pos()[env_ids, 0:2]
        env._cow_opp[env_ids] = opp
        env._cow_opp_vel[env_ids] = 0.0
        env._cow_est[env_ids] = opp
        env._cow_est_vel[env_ids] = 0.0
        env._cow_vis[env_ids] = 1.0
        env._cow2_P[env_ids] = R
        env._cow2_ball0[env_ids] = ball
        rel = cow2_util.world_to_heading(R - opp, frame)
        env._cow2_pang[env_ids] = torch.atan2(rel[:, 1], rel[:, 0])
        env._cow2_pside[env_ids] = torch.sign(rel[:, 1])
        env._cow2_touches[env_ids] = 0.0
        env._cow2_prev_pd[env_ids] = torch.linalg.norm(R - ball, dim=-1)
        env._cow2d_prev_rd[env_ids] = torch.linalg.norm(R - root, dim=-1)
        env._cow2d_ocont[env_ids] = False
        env._cow2d_tball[env_ids] = -1.0
        env._cow2_phase[env_ids] = cow2_util.PH_CTRL
        env._cow2_since[env_ids] = 0.0
        env._drib_cmd[env_ids] = cow2_util.target_cmd(ball, R, heading, env._cow2_p_scale, env._cow2_cmd_decel())
        return

    def _update_cow2_region(self, cow):
        """Stage D tick (doc 40 sec 4b): reach the region P (radius cow2_d_reg_r) with robot + controlled ball,
        past a still opponent. Ends: success | timeout (d_tmax) | ball lost | ball hits the opponent | ball OOB."""
        env = self._env
        char_id = env._get_char_id()
        dt = env._engine.get_timestep()
        cf = cow.float()
        root3 = env._engine.get_root_pos(char_id)
        root = root3[:, 0:2]
        ball3 = env._get_ball_pos()
        ball = ball3[:, 0:2]
        if (env._cow2_d_opp_speed > 0.0):  # D3: opponent closes on the ball (pos + vel are in the task obs)
            u = ball - env._cow_opp
            u = u / torch.clamp(torch.linalg.norm(u, dim=-1, keepdim=True), min=1.0e-6)
            ov = torch.where(cow.unsqueeze(-1), u * env._cow2_d_opp_speed, torch.zeros_like(u))
            env._cow_opp_vel[:] = ov
            env._cow_opp[:] = env._cow_opp + ov * dt
        env._diag.add_mean("cow2d_opp_speed", cow.float() * torch.linalg.norm(env._cow_opp_vel, dim=-1))
        vel = env._cow_ball_friction(cow)
        speed = torch.linalg.norm(vel, dim=-1)
        dist = torch.linalg.norm(ball - root, dim=-1)
        fd = env._min_foot_ball_dist(ball3)
        R = env._cow2_P
        pd = torch.linalg.norm(R - ball, dim=-1)
        rd = torch.linalg.norm(R - root, dim=-1)
        env._cow2_since[:] = torch.where(cow, env._cow2_since + dt, env._cow2_since)
        t = env._cow2_since
        hit_ev = cow2_util.touch_start(env._cow2_prev_fd, fd, env._cow2_prev_speed, speed, env._cow2_touch_dist,
                                       env._kick_contact_min_gain, env._cow2_touch_speed) & cow
        env._cow2_touches[:] = env._cow2_touches + hit_ev.float()
        ocont = cow & (torch.linalg.norm(root - env._cow_opp, dim=-1) < env._cow2_d_opp_r)
        env._cow2d_ocont[:] = env._cow2d_ocont | ocont
        bcont = cow & (torch.linalg.norm(ball - env._cow_opp, dim=-1) < env._cow2_d_ball_opp_r)
        off = env._field_offset
        oob = cow & (((ball[:, 0] - off[:, 0]).abs() > 0.5 * env._field_length)
                     | ((ball[:, 1] - off[:, 1]).abs() > 0.5 * env._field_width))
        lost = cow & (dist > env._cow2_lost_dist) & ~bcont & ~oob
        succ = cow & (pd <= env._cow2_d_reg_r) & (rd <= env._cow2_d_reg_r) & ~bcont & ~oob
        if (not env._cow2_d_free_run):
            succ = succ & (fd <= env._cow2_cap_dist)
        if (env._cow2_d_ball_vmax > 0.0):
            succ = succ & (speed <= env._cow2_d_ball_vmax)
        t_bonus = t
        fail_rec = torch.zeros_like(succ)
        if (env._cow2_d_recover_s > 0.0):  # option C: success only if the robot recovers within recover_s of the ball arrival
            ball_in = cow & (pd <= env._cow2_d_reg_r) & ~bcont & ~oob
            env._cow2d_tball[:] = torch.where(ball_in & (env._cow2d_tball < 0.0), t, env._cow2d_tball)
            armed = cow & (env._cow2d_tball >= 0.0)
            in_win = armed & ((t - env._cow2d_tball) <= env._cow2_d_recover_s + 1.0e-6)
            succ = succ & in_win
            fail_rec = armed & ~succ & ~in_win & ~bcont & ~oob & ~lost
            if (not env._cow2_d_free_run):
                t_bonus = torch.where(env._cow2d_tball >= 0.0, env._cow2d_tball, t)
        fail_time = (cow & ~succ & ~bcont & ~oob & ~lost & (t >= env._cow2_d_tmax - 1.0e-6)) | fail_rec

        # rewards
        near = dribble_util.compute_dribble_near_weight(dist, env._drib_near_dist, env._drib_far_dist)
        chase_r = soccer_util.compute_ball_chase_reward(root3, env._prev_root_pos, ball3, env._steer_stop_dist,
                                                        env._steer_speed_max, dt, env._ball_chase_vel_scale)
        pc = env._cow2_d_prog_clip
        prog = torch.clamp((env._cow2_prev_pd - pd) / dt, -pc, pc)
        rprog = torch.clamp((env._cow2d_prev_rd - rd) / dt, -pc, pc)
        bonus = torch.clamp(1.0 - t_bonus / env._cow2_d_tmax, min=0.0) \
            * torch.clamp(1.0 - env._cow2_d_touch_k * torch.clamp(env._cow2_touches - 1.0, min=0.0), min=0.0)
        fallen = root3[:, 2] < 0.45
        r_chase = env._reward_cow2_chase_w * cf * (1.0 - near) * chase_r
        r_prog = env._reward_cow2_d_prog_w * cf * prog
        r_rprog = env._reward_cow2_d_rprog_w * cf * rprog
        r_succ = env._reward_cow2_d_succ_w * succ.float() * bonus
        r_ocont = -env._reward_cow2_d_ocont_w * ocont.float()
        r_xtouch = -env._reward_cow2_d_xtouch_w * (hit_ev & (env._cow2_touches > 1.0)).float()
        hinv = torch_util.calc_heading_quat_inv(env._engine.get_root_rot(char_id))
        v_ball_h = torch_util.quat_rotate(hinv, torch.cat([vel, torch.zeros_like(vel[:, 0:1])], dim=-1))[:, 0:2]
        verr = torch.clamp(torch.linalg.norm(env._drib_cmd - v_ball_h, dim=-1), max=2.0)
        r_verr = -env._reward_cow2_d_verr_w * cf * verr
        env._diag.add_mean("cow2d_verr", cf * verr)
        r_bcont = -env._reward_cow2_d_bcont_w * bcont.float()
        r_oob = -env._reward_cow2_d_oob_w * oob.float()
        r_lost = -env._reward_cow2_lost_w * lost.float()
        r_timeout = -env._reward_cow2_timeout_w * fail_time.float()
        r_fall = -env._reward_cow2_fall_w * fallen.float()
        r_wait = -env._reward_cow2_wait_w * cf
        r = r_chase + r_prog + r_rprog + r_succ + r_ocont + r_xtouch + r_bcont + r_oob + r_lost + r_timeout + r_fall + r_wait + r_verr
        if (env._cow2_replace_reward):
            env._task_reward_buf[:] = torch.where(cow, r, env._task_reward_buf)
        else:
            env._task_reward_buf[:] = env._task_reward_buf + cf * r

        d = env._diag
        d.add_mean("cow2_frac", cf)
        for name, val in (("chase", r_chase), ("d_prog", r_prog), ("d_rprog", r_rprog), ("d_succ", r_succ),
                          ("d_ocont", r_ocont), ("d_xtouch", r_xtouch), ("d_verr", r_verr), ("d_bcont", r_bcont), ("d_oob", r_oob), ("lost", r_lost),
                          ("timeout", r_timeout), ("fall", r_fall), ("wait", r_wait)):
            d.add_mean("reward_cow2_" + name, cf * val)
        d.add_sum("cow2d_succ", succ.float())
        d.add_sum("cow2d_succ_fast", (succ & (t <= env._cow2_d_fast_s + 1.0e-6)).float())
        d.add_sum("cow2d_succ_time", succ.float() * t)
        d.add_sum("cow2d_succ_touches", succ.float() * env._cow2_touches)
        d.add_sum("cow2d_succ_le3", (succ & (env._cow2_touches <= 3.0)).float())
        d.add_sum("cow2d_timeout", fail_time.float())
        d.add_sum("cow2d_lost", lost.float())
        d.add_sum("cow2d_bcont", bcont.float())
        d.add_sum("cow2d_oob", oob.float())
        end = succ | fail_time | lost | bcont | oob
        d.add_sum("cow2d_ocont_ep", (end & env._cow2d_ocont).float())
        d.add_sum("cow2d_ocont_steps", ocont.float())
        d.add_sum("cow2d_steps", cf)
        if (getattr(env, "_cow2d_log", None) is not None and bool(end.any())):  # eval only: per-scenario rows
            code = succ.float() * 1 + fail_time.float() * 2 + lost.float() * 3 + bcont.float() * 4 + oob.float() * 5
            env._cow2d_log.append(torch.stack([code, t.clone(), env._cow2_touches.clone(), env._cow2d_ocont.float(),
                                                env._cow2_pang.clone(), pd, env._cow2d_tball.clone()], dim=-1)[end].cpu())

        env._cow2_prev_fd[:] = fd
        env._cow2_prev_speed[:] = speed
        env._cow2_prev_pd[:] = pd
        env._cow2d_prev_rd[:] = rd
        ids = end.nonzero(as_tuple=False).flatten()
        if (len(ids) > 0):
            env._cow2_spawn(ids)
            if (env._virtual_perception):
                env._reset_perception(ids)
            env._record_reset_prev_states(ids)
        ball = env._get_ball_pos()[:, 0:2]
        cids = cow.nonzero(as_tuple=False).flatten()
        if (len(cids) > 0):
            tgt = env._cow2_P[cids]
            if (env._cow2_d_bypass_clear > 0.0):
                tgt = cow2_util.bypass_target(ball[cids], env._cow_opp[cids], tgt, env._cow2_d_bypass_clear)
                env._diag.add_mean("cow2d_cmd_bypass", (tgt != env._cow2_P[cids]).any(-1).float())
            env._drib_cmd[cids] = cow2_util.target_cmd(ball[cids], tgt, env._cow_heading_dir(cids),
                                                        env._cow2_p_scale, env._cow2_cmd_decel(), env._cow2_d_v_arr) * env._cow2_d_cmd_gain
            env._diag.add_mean("cow2d_cmd_speed", torch.linalg.norm(env._drib_cmd[cids], dim=-1))
        return

    def _update_cow2(self, cow=None):
        env = self._env
        if (cow is None and env._cow2_stage >= 2):
            mA = env._cow_mode & env._cow2_isA
            if (env._cow2_stage == 3):
                env._update_cow2_region(env._cow_mode & ~env._cow2_isA)
            else:
                env._update_cow2_target(env._cow_mode & ~env._cow2_isA)
            if (env._cow2_mix_a > 0.0):
                env._diag.add_mean("cow2_mixa_frac", mA.float())
                env._update_cow2(mA)
            return
        """Stage A tick: seek (reach + settle the ball) -> hold (keep it close) -> respawn; rewards replace the
        task reward of cow envs (cow2_replace_reward), diagnostics cow2_*."""
        char_id = env._get_char_id()
        dt = env._engine.get_timestep()
        if (cow is None):
            cow = env._cow_mode
        cf = cow.float()
        root3 = env._engine.get_root_pos(char_id)
        root = root3[:, 0:2]
        ball = env._get_ball_pos()[:, 0:2]
        vel = env._cow_ball_friction(cow)
        rspeed = torch.linalg.norm(env._engine.get_root_vel(char_id)[:, 0:2], dim=-1)
        dist = torch.linalg.norm(ball - root, dim=-1)
        speed = torch.linalg.norm(vel, dim=-1)

        seek = cow & (env._cow2_phase == cow2_util.PH_SEEK)
        hold_ph = cow & (env._cow2_phase == cow2_util.PH_HOLD)
        env._cow2_since[:] = torch.where(cow, env._cow2_since + dt, env._cow2_since)
        env._cow2_hold[:] = torch.where(seek, cow2_util.capture_step(env._cow2_hold, dist, speed, dt, env._cow2_cap_dist,
                                                                      env._cow2_cap_speed), env._cow2_hold)
        env._cow2_htime[:] = torch.where(hold_ph, env._cow2_htime + dt, env._cow2_htime)
        cap = seek & (env._cow2_hold >= env._cow2_cap_hold - 1.0e-6)
        cap_time = env._cow2_since - env._cow2_cap_hold
        lost = cow & (dist > env._cow2_lost_dist)
        fail_time = seek & ~cap & ~lost & (env._cow2_since >= env._cow2_seek_s)
        succ = hold_ph & ~lost & (env._cow2_htime >= env._cow2_hold_s)
        env._cow2_phase[:] = torch.where(cap & ~lost, torch.full_like(env._cow2_phase, cow2_util.PH_HOLD), env._cow2_phase)
        env._cow2_htime[:] = torch.where(cap, torch.zeros_like(env._cow2_htime), env._cow2_htime)

        # rewards
        near = dribble_util.compute_dribble_near_weight(dist, env._drib_near_dist, env._drib_far_dist)
        ctrl = near * torch.exp(-torch.square(dist - env._cow_dstar) / env._cow_sigma_d) \
            * torch.exp(-torch.square(speed) / env._cow_sigma_v)
        chase_r = soccer_util.compute_ball_chase_reward(root3, env._prev_root_pos, env._get_ball_pos(), env._steer_stop_dist,
                                                        env._steer_speed_max, dt, env._ball_chase_vel_scale)
        idle = seek & (rspeed < env._cow2_still_speed) & (dist > env._cow2_cap_dist)
        fallen = root3[:, 2] < 0.45
        r_ctrl = env._reward_cow2_ctrl_w * ctrl
        r_chase = env._reward_cow2_chase_w * (1.0 - near) * chase_r
        r_cap = env._reward_cow2_cap_w * cap.float()
        r_idle = -env._reward_cow2_idle_w * idle.float()
        r_lost = -env._reward_cow2_lost_w * lost.float()
        r_timeout = -env._reward_cow2_timeout_w * fail_time.float()
        r_fall = -env._reward_cow2_fall_w * fallen.float()
        r = r_ctrl + r_chase + r_cap + r_idle + r_lost + r_timeout + r_fall
        if (env._cow2_replace_reward):
            env._task_reward_buf[:] = torch.where(cow, r, env._task_reward_buf)
        else:
            env._task_reward_buf[:] = env._task_reward_buf + cf * r

        d = env._diag
        d.add_mean("cow2_frac", cf)
        for name, val in (("ctrl", r_ctrl), ("chase", r_chase), ("cap", r_cap), ("idle", r_idle), ("lost", r_lost),
                          ("timeout", r_timeout), ("fall", r_fall)):
            d.add_mean("reward_cow2_" + name, cf * val)
        d.add_sum("cow2_cap", cap.float())
        d.add_sum("cow2_cap5", (cap & (cap_time <= 5.0 + 1.0e-6)).float())
        d.add_sum("cow2_cap_time", cap.float() * cap_time)
        d.add_sum("cow2_fail_time", fail_time.float())
        d.add_sum("cow2_lost_seek", (lost & seek).float())
        d.add_sum("cow2_lost_hold", (lost & hold_ph).float())
        d.add_sum("cow2_succ", succ.float())
        d.add_sum("cow2_seek_steps", (seek & (dist > env._cow2_cap_dist)).float())  # still fraction: ball not yet reached
        d.add_sum("cow2_seek_still", idle.float())
        d.add_sum("cow2_hold_steps", hold_ph.float())
        d.add_sum("cow2_hold_near", (hold_ph & (dist < 1.0)).float())
        d.add_sum("cow2_hold_dist", hold_ph.float() * dist)

        ids = (succ | fail_time | lost).nonzero(as_tuple=False).flatten()
        if (len(ids) > 0):
            env._cow2_spawn(ids)
            if (env._virtual_perception):
                env._reset_perception(ids)
            env._record_reset_prev_states(ids)
        return

    def _update_cow2_target(self, cow=None):
        """Stage B tick (doc 40 v2): CTRL (reach the ball, touch it to >= touch_speed) -> TOUCH (until the ball
        is > touch_end from the foot: rest prediction, touch reward) -> ROLL (until the ball rests: hit if
        <= hit_dist from P, hit reward) -> new P around the ball. Extra touches while rolling are counted."""
        env = self._env
        char_id = env._get_char_id()
        dt = env._engine.get_timestep()
        if (cow is None):
            cow = env._cow_mode
        cf = cow.float()
        root3 = env._engine.get_root_pos(char_id)
        root = root3[:, 0:2]
        ball3 = env._get_ball_pos()
        ball = ball3[:, 0:2]
        vel = env._cow_ball_friction(cow)
        rspeed = torch.linalg.norm(env._engine.get_root_vel(char_id)[:, 0:2], dim=-1)
        dist = torch.linalg.norm(ball - root, dim=-1)
        speed = torch.linalg.norm(vel, dim=-1)
        fd = env._min_foot_ball_dist(ball3)
        if (env._cow2_pow_prob > 0.0):  # S2b: rest target on the current ball->T line (frozen while the ball rolls)
            _u = env._cow2_T - ball
            _dT = torch.linalg.norm(_u, dim=-1, keepdim=True)
            _Pe = ball + _u / torch.clamp(_dT, min=1.0e-6) * (_dT + (env._cow2_vT * env._cow2_vT).unsqueeze(-1) / (2.0 * float(env._cow_ball_decel)))
            _mv = cow & (env._cow2_phase != cow2_util.PH_ROLL) & (env._cow2_vT > 0.0)
            env._cow2_P[:] = torch.where(_mv.unsqueeze(-1), _Pe, env._cow2_P)
        P = env._cow2_P
        pd = torch.linalg.norm(P - ball, dim=-1)
        ph = env._cow2_phase
        ctrl_ph = cow & (ph == cow2_util.PH_CTRL)
        touch_ph = cow & (ph == cow2_util.PH_TOUCH)
        roll_ph = cow & (ph == cow2_util.PH_ROLL)
        env._cow2_since[:] = torch.where(cow, env._cow2_since + dt, env._cow2_since)

        hit_ev = cow2_util.touch_start(env._cow2_prev_fd, fd, env._cow2_prev_speed, speed, env._cow2_touch_dist,
                                       env._kick_contact_min_gain, env._cow2_touch_speed) & cow
        first = hit_ev & ctrl_ph
        extra = hit_ev & roll_ph
        touch_time = env._cow2_since.clone()
        env._cow2_touches[:] = env._cow2_touches + hit_ev.float() * (ctrl_ph | roll_ph).float()
        # touch end: the ball left the foot -> predicted rest point, touch reward (paid once per touch)
        # (a ball kept at the foot past seek_s, i.e. carried instead of touched, also ends the touch)
        end_t = ((touch_ph & ((fd > env._cow2_touch_end) | (env._cow2_since >= env._cow2_seek_s)))
                 | (first & (fd > env._cow2_touch_end)))
        pred = cow2_util.predict_rest(ball, vel, env._cow_ball_decel)
        env._cow2_pred[:] = torch.where(end_t.unsqueeze(-1), pred, env._cow2_pred)
        stay_set = first if env._cow2_stay_first else end_t
        env._cow2_stay_pos[:] = torch.where(stay_set.unsqueeze(-1), root3[:, 0:2], env._cow2_stay_pos)
        stay_d = torch.linalg.norm(root3[:, 0:2] - env._cow2_stay_pos, dim=-1)  # drift since the touch ended
        # area scenario: tolerance and sigma grow with the distance d0 = |P - ball0| (k = 0: constants, old behaviour)
        d0, hit_d, sig = env._area_task.tolerance(P)
        touch_r = cow2_util.touch_target_reward(pred, P, sig)
        # robot "still and in a good pose": slow, torso upright, standing height, low trunk angular speed
        up_z, rstill = env._area_task.robot_still(char_id, rspeed, root3)
        # rest: slow for rest_hold s while rolling (or roll timeout)
        slow = speed < env._cow2_rest_speed
        if (env._cow2_area_ball_vmax > 0.0):  # a ball still rolling slowly inside the area counts as arrived
            slow = slow | ((speed < env._cow2_area_ball_vmax) & (pd <= hit_d))
        if (env._cow2_area_still):  # the scenario ends only with the robot still (or on the roll timeout)
            slow = slow & rstill
        env._cow2_hold[:] = torch.where(roll_ph & slow, env._cow2_hold + dt, torch.where(roll_ph, torch.zeros_like(env._cow2_hold), env._cow2_hold))
        env._cow2_htime[:] = torch.where(roll_ph, env._cow2_htime + dt, env._cow2_htime)
        rest = roll_ph & ((env._cow2_hold >= env._cow2_rest_hold - 1.0e-6) | (env._cow2_htime >= env._cow2_roll_s))
        err = pd
        hit = rest & (err <= hit_d)
        succ = hit & rstill if env._cow2_area_still else hit
        if (env._cow2_stay_r > 0.0):
            succ = succ & (stay_d <= env._cow2_stay_r)
        if (env._cow2_max_touches > 0.0):
            succ = succ & (env._cow2_touches <= env._cow2_max_touches)
        # S2b pass metric (eval): closest approach of the rolling ball to T and its speed there; the event fires once
        # per target, when the ball moves away from T (> 5 cm past the minimum) or rests
        td = torch.linalg.norm(env._cow2_T - ball, dim=-1)
        trk = roll_ph & ~env._cow2_tdone
        closer = trk & (td < env._cow2_tmin)
        env._cow2_tmin[:] = torch.where(closer, td, env._cow2_tmin)
        env._cow2_tspd[:] = torch.where(closer, speed, env._cow2_tspd)
        pev = trk & ((td > env._cow2_tmin + 0.05) | rest)
        env._cow2_tdone[:] = env._cow2_tdone | pev
        pok = pev & (env._cow2_tmin <= env._cow2_pow_tol_d) & (torch.abs(env._cow2_tspd - env._cow2_vT) <= env._cow2_pow_tol_v)
        hit_r = cow2_util.touch_target_reward(ball, P, sig)
        lost = cow & (dist > env._cow2_lost_dist) & ~rest
        fail_time = ctrl_ph & ~first & (env._cow2_since >= env._cow2_seek_s)
        env._cow2_tdur[:] = torch.where(touch_ph, env._cow2_tdur + dt, torch.zeros_like(env._cow2_tdur))
        carry = touch_ph & ~end_t & (env._cow2_tdur >= env._cow2_touch_max_s - 1.0e-6)
        if (env._cow2_touch_max_fail):
            fail_time = fail_time | carry

        # phase transitions
        new_ph = ph.clone()
        new_ph = torch.where(first, torch.full_like(ph, cow2_util.PH_TOUCH), new_ph)
        new_ph = torch.where(end_t, torch.full_like(ph, cow2_util.PH_ROLL), new_ph)
        new_ph = torch.where(extra & (fd <= env._cow2_touch_end), torch.full_like(ph, cow2_util.PH_TOUCH), new_ph)
        env._cow2_phase[:] = torch.where(cow, new_ph, ph)
        env._cow2_htime[:] = torch.where(end_t & ~roll_ph, torch.zeros_like(env._cow2_htime), env._cow2_htime)

        # rewards
        near = dribble_util.compute_dribble_near_weight(dist, env._drib_near_dist, env._drib_far_dist)
        chase_r = soccer_util.compute_ball_chase_reward(root3, env._prev_root_pos, ball3, env._steer_stop_dist,
                                                        env._steer_speed_max, dt, env._ball_chase_vel_scale)
        idle = ctrl_ph & (rspeed < env._cow2_still_speed) & (dist > env._cow2_cap_dist)
        fallen = root3[:, 2] < 0.45
        prog = torch.clamp((env._cow2_prev_pd - pd) / dt, -1.0, 1.0)  # m/s of the ball toward P, in [-1, 1] like drib_prog
        r_chase = env._reward_cow2_chase_w * ctrl_ph.float() * (1.0 - near) * chase_r
        r_prog = env._reward_cow2_prog_w * (roll_ph.float() if env._cow2_prog_roll_only else cf) * prog
        r_touch = env._reward_cow2_touch_w * (end_t & (env._cow2_touches <= 1.0)).float() * touch_r  # 1st touch only
        rel_ev = end_t & (env._cow2_touches <= 1.0)
        to_p = P - ball
        d_p = torch.linalg.norm(to_p, dim=-1)
        v_req = torch.sqrt(2.0 * env._cow_ball_decel * d_p).unsqueeze(-1) * to_p / torch.clamp_min(d_p, 1.0e-6).unsqueeze(-1)
        rel_err = torch.linalg.norm(vel - v_req, dim=-1)
        rel_r = torch.exp(-torch.square(rel_err / env._cow2_rel_sigma))
        r_rel = env._reward_cow2_rel_w * rel_ev.float() * rel_r
        r_sep = env._reward_cow2_sep_w * touch_ph.float() * torch.clamp((fd - env._cow2_prev_fd) / dt, -1.0, 1.0)
        rf = rel_ev.float()
        cosang = torch.sum(vel * to_p, dim=-1) / torch.clamp_min(speed * d_p, 1.0e-6)
        r_hit = env._reward_cow2_hit_w * rest.float() * hit_r
        r_idle = -env._reward_cow2_idle_w * idle.float()
        r_lost = -env._reward_cow2_lost_w * lost.float()
        r_timeout = -env._reward_cow2_timeout_w * fail_time.float()
        r_fall = -env._reward_cow2_fall_w * fallen.float()
        # pre-touch setup potential: ball still in CTRL, so only the robot moves between steps
        to_p = P - ball
        to_p = to_p / torch.clamp(torch.linalg.norm(to_p, dim=-1, keepdim=True), min=1.0e-6)
        def _setup_pot(rxy):
            v = ball - rxy
            v = v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=1.0e-6)
            return (v * to_p).sum(-1)
        setup_pot = _setup_pot(root)
        setup_gate = (ctrl_ph & (dist < env._cow2_setup_dist)).float()
        r_setup = env._reward_cow2_setup_w * setup_gate * (setup_pot - _setup_pot(env._prev_root_pos[:, 0:2]))
        r_wait = -env._reward_cow2_wait_w * ctrl_ph.float()
        r_still = env._reward_cow2_still_w * roll_ph.float() * torch.exp(-torch.square(rspeed / max(env._cow2_still_sigma, 1.0e-6)))
        if env._cow2_still_tilt_sigma > 0.0:
            r_still = r_still * torch.exp(-torch.square((1.0 - up_z).clamp(min=0.0) / env._cow2_still_tilt_sigma))
        stay_ph = (roll_ph | touch_ph) if env._cow2_stay_touch else roll_ph
        r_stay = -env._reward_cow2_stay_w * stay_ph.float() * torch.clamp(stay_d, max=env._cow2_stay_clamp)
        r_still = r_still + r_stay
        r_retouch = -env._reward_cow2_retouch_w * extra.float()
        r_succ = env._reward_cow2_succ_w * succ.float()
        r_pass = env._reward_cow2_pass_w * pok.float()
        r = (r_chase + r_prog + r_touch + r_hit + r_idle + r_lost + r_timeout + r_fall + r_setup + r_wait + r_rel + r_sep
             + r_still + r_retouch + r_succ + r_pass)
        if (env._cow2_replace_reward):
            env._task_reward_buf[:] = torch.where(cow, r, env._task_reward_buf)
        else:
            env._task_reward_buf[:] = env._task_reward_buf + cf * r

        d = env._diag
        d.add_mean("cow2_frac", cf)
        for name, val in (("chase", r_chase), ("prog", r_prog), ("touch", r_touch), ("hit", r_hit), ("idle", r_idle),
                          ("lost", r_lost), ("timeout", r_timeout), ("fall", r_fall), ("setup", r_setup), ("wait", r_wait),
                          ("rel", r_rel), ("sep", r_sep), ("still", r_still), ("retouch", r_retouch), ("succ", r_succ), ("pass", r_pass)):
            d.add_mean("reward_cow2_" + name, cf * val)
        # area scenario (doc 43): success, robot-still at rest, distance buckets (near < 3 m, mid 3-7 m, far >= 7 m)
        d.add_sum("cow2b_succ", succ.float())
        d.add_sum("cow2b_rest_still", (rest & rstill).float())
        d.add_sum("cow2b_up_z", rest.float() * up_z)
        d.add_sum("cow2b_stay_d", rest.float() * stay_d)
        d.add_sum("cow2b_stay_ok", (rest & (stay_d <= 0.5)).float())
        d.add_sum("cow2b_roll_n", roll_ph.float())
        d.add_sum("cow2b_roll_moving", (roll_ph & (rspeed > 0.2)).float())
        d.add_sum("cow2b_d0", rest.float() * d0)
        for nm, bk in (("near", d0 < 3.0), ("mid", (d0 >= 3.0) & (d0 < 7.0)), ("far", d0 >= 7.0)):
            d.add_sum("cow2b_rest_" + nm, (rest & bk).float())
            d.add_sum("cow2b_succ_" + nm, (succ & bk).float())
            d.add_sum("cow2b_err_" + nm, (rest & bk).float() * err)
        d.add_sum("cow2c_sep_n", touch_ph.float())
        d.add_sum("cow2c_sep_v", touch_ph.float() * torch.clamp((fd - env._cow2_prev_fd) / dt, -1.0, 1.0))
        d.add_sum("cow2c_rel_n", rf)
        d.add_sum("cow2c_rel_err", rf * rel_err)
        d.add_sum("cow2c_rel_r", rf * rel_r)
        d.add_sum("cow2c_rel_spd_err", rf * torch.abs(speed - torch.linalg.norm(v_req, dim=-1)))
        d.add_sum("cow2c_rel_ang45", rf * (cosang < 0.7071).float())
        d.add_mean("cow2b_setup_pot", setup_gate * setup_pot)
        d.add_sum("cow2b_setup_steps", setup_gate)
        d.add_sum("cow2b_touch_pot", first.float() * setup_pot)  # alignment at the 1st touch
        d.add_sum("cow2b_touch1", first.float())
        d.add_sum("cow2b_touch_le3", (first & (touch_time <= 3.0 + 1.0e-6)).float())
        d.add_sum("cow2b_rest", rest.float())
        d.add_sum("cow2b_hit", hit.float())
        d.add_sum("cow2p_ev", pev.float())
        d.add_sum("cow2p_ok", pok.float())
        d.add_sum("cow2p_ok_pow", (pok & (env._cow2_vT > 0.0)).float())
        d.add_sum("cow2p_ev_pow", (pev & (env._cow2_vT > 0.0)).float())
        d.add_sum("cow2p_fail_pow", ((fail_time | lost) & (env._cow2_vT > 0.0)).float())
        d.add_sum("cow2p_dmin", pev.float() * env._cow2_tmin)
        d.add_sum("cow2p_verr", pev.float() * torch.abs(env._cow2_tspd - env._cow2_vT))
        d.add_sum("cow2p_vsgn", pev.float() * (env._cow2_tspd - env._cow2_vT))
        for _nm, _lo, _hi in (("lo", 0.0, 1.0), ("mid", 1.0, 1.6), ("hi", 1.6, 99.0)):
            _m = (env._cow2_vT > _lo) & (env._cow2_vT <= _hi)
            d.add_sum("cow2p_ev_" + _nm, (pev & _m).float())
            d.add_sum("cow2p_ok_" + _nm, (pok & _m).float())
            d.add_sum("cow2p_vsgn_" + _nm, (pev & _m).float() * (env._cow2_tspd - env._cow2_vT))
            d.add_sum("cow2p_dok_" + _nm, (pev & _m & (env._cow2_tmin <= env._cow2_pow_tol_d)).float())
        d.add_sum("cow2b_err", rest.float() * err)
        d.add_sum("cow2b_err_le1", (rest & (err <= 1.0)).float())
        d.add_sum("cow2b_pred_err", rest.float() * torch.linalg.norm(env._cow2_pred - ball, dim=-1))
        d.add_sum("cow2b_pred_le02", (rest & (torch.linalg.norm(env._cow2_pred - ball, dim=-1) <= 0.2)).float())
        d.add_sum("cow2b_touches", rest.float() * env._cow2_touches)
        d.add_sum("cow2b_one_touch", (rest & (env._cow2_touches <= 1.0)).float())
        d.add_sum("cow2b_fail_time", fail_time.float())
        d.add_sum("cow2b_lost", lost.float())
        for nm, sd in (("pos", env._cow2_pside > 0), ("neg", env._cow2_pside < 0)):
            d.add_sum("cow2b_rest_" + nm, (rest & sd).float())
            d.add_sum("cow2b_hit_" + nm, (hit & sd).float())
        d.add_sum("cow2b_ctrl_steps", (ctrl_ph & (dist > env._cow2_cap_dist)).float())
        d.add_sum("cow2b_ctrl_still", idle.float())
        # stage C cycle: capture -> touch -> hit rest -> recapture (robot within cap_dist), timed from the capture
        near_b = cow & (dist < env._cow2_cap_dist)
        run = env._cow2_cyc_clock >= 0.0
        env._cow2_cyc_clock[:] = torch.where(cow & run, env._cow2_cyc_clock + dt, env._cow2_cyc_clock)
        recap = env._cow2_cyc_pend & near_b
        d.add_sum("cow2c_cyc", recap.float())
        d.add_sum("cow2c_cyc_T", (recap & (env._cow2_cyc_clock <= env._cow2_cyc_T + 1.0e-6)).float())
        d.add_sum("cow2c_cyc_time", recap.float() * env._cow2_cyc_clock)
        r_cyc = env._reward_cow2_cyc_w * (recap & (env._cow2_cyc_clock <= env._cow2_cyc_T + 1.0e-6)).float()
        env._task_reward_buf[:] = env._task_reward_buf + cf * r_cyc
        d.add_mean("reward_cow2_cyc", cf * r_cyc)
        start = (ctrl_ph & near_b & ~run) | recap  # the recapture starts the next cycle
        env._cow2_cyc_clock[:] = torch.where(start, torch.zeros_like(env._cow2_cyc_clock), env._cow2_cyc_clock)
        env._cow2_cyc_pend[:] = torch.where(recap, torch.zeros_like(env._cow2_cyc_pend), env._cow2_cyc_pend)
        env._cow2_cyc_pend[:] = env._cow2_cyc_pend | (hit & (env._cow2_cyc_clock >= 0.0))
        env._cow2_cyc_clock[:] = torch.where(rest & ~hit, -torch.ones_like(env._cow2_cyc_clock), env._cow2_cyc_clock)
        # where the time goes (per cow step): ctrl (before the 1st touch), touch (ball at the foot), roll
        d.add_sum("cow2c_ph_ctrl", ctrl_ph.float())
        d.add_sum("cow2c_carry", (carry & (env._cow2_tdur < env._cow2_touch_max_s + dt - 1.0e-6)).float())  # once per carry
        d.add_sum("cow2c_ph_touch", touch_ph.float())
        d.add_sum("cow2c_ph_roll", roll_ph.float())
        d.add_sum("cow2c_ph_pend", (cow & env._cow2_cyc_pend).float())
        if (getattr(env, "_cow2_fail_log", None) is not None and bool((fail_time | lost).any())):  # eval only: P angle of failed scenarios
            env._cow2_fail_log.append(env._cow2_pang[fail_time | lost].cpu())
        if (getattr(env, "_cow2_err_log", None) is not None and bool(rest.any())):  # eval only: per-scenario rows
            # signed error of the rest point in the ball0->P frame: along > 0 = overshoot, lat = sideways miss
            ax = env._cow2_P - env._cow2_ball0
            ax = ax / torch.clamp(torch.linalg.norm(ax, dim=-1, keepdim=True), min=1.0e-6)
            e = ball - env._cow2_P
            e_along = (e * ax).sum(-1)
            e_lat = e[:, 1] * ax[:, 0] - e[:, 0] * ax[:, 1]
            env._cow2_err_log.append(torch.stack([err, torch.linalg.norm(env._cow2_pred - ball, dim=-1),
                                                   env._cow2_touches, env._cow2_pside, e_along, e_lat,
                                                   env._cow2_pang],
                                                  dim=-1)[rest].cpu())

        env._cow2_prev_fd[:] = fd
        env._cow2_prev_speed[:] = speed
        env._cow2_prev_pd[:] = pd
        ids = rest.nonzero(as_tuple=False).flatten()  # ball at rest: next P around it, the ball stays
        if (len(ids) > 0 and env._cow2_mix_a > 0.0):  # or, with prob cow2_mix_a, a stage-A scenario
            to_a = torch.rand(len(ids), device=env._device) < env._cow2_mix_a
            a_ids = ids[to_a]
            ids = ids[~to_a]
            if (len(a_ids) > 0):
                env._cow2_spawn(a_ids, is_a=True)
                if (env._virtual_perception):
                    env._reset_perception(a_ids)
                env._record_reset_prev_states(a_ids)
        if (len(ids) > 0 and env._cow2_area_respawn):  # area scenario: a fresh scenario around the (standing) robot
            env._cow2_spawn(ids)
            if (env._virtual_perception):
                env._reset_perception(ids)
            env._record_reset_prev_states(ids)
        elif (len(ids) > 0):
            env._cow2_new_target(ids)
        ids = (lost | fail_time).nonzero(as_tuple=False).flatten()  # respawn the ball near the robot (+ new P)
        if (len(ids) > 0):
            env._cow2_spawn(ids)
            if (env._virtual_perception):
                env._reset_perception(ids)
            env._record_reset_prev_states(ids)
        ball = env._get_ball_pos()[:, 0:2]
        # P as the dribble command, re-expressed in the current heading every tick
        cids = cow.nonzero(as_tuple=False).flatten()
        if (len(cids) > 0):
            if (env._cow2_pow_prob > 0.0):  # S2b: aim at T from the current ball, launch speed sqrt(v_T^2 + 2 a d)
                env._drib_cmd[cids] = cow2_util.target_cmd(ball[cids], env._cow2_T[cids], env._cow_heading_dir(cids),
                                                            env._cow2_p_scale, env._cow2_cmd_decel(),
                                                            env._cow2_vT[cids].unsqueeze(-1))
            else:
                env._drib_cmd[cids] = cow2_util.target_cmd(ball[cids], env._cow2_P[cids], env._cow_heading_dir(cids),
                                                            env._cow2_p_scale, env._cow2_cmd_decel())
            if (env._cow2_roll_zero_cmd):
                rz = cids[env._cow2_phase[cids] == cow2_util.PH_ROLL]
                env._drib_cmd[rz] = 0.0
        return
