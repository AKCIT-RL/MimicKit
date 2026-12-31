"""Nav (velocity-command) task of the soccer env (docs/t1/48, F3 passo 2).

Map of the nav logic that used to live inline in task_soccer_env.py:
  methods moved here (the env keeps thin wrappers with the same names/signatures):
    _nav_active, _reset_nav_mode, _resample_nav_cmd, _update_nav_cmd, _update_k2n_events,
    set_nav_mode, _cache_nav_reward
  state (kept as env attributes, names unchanged): _nav_mode, _nav_cmd, _nav_cmd_set_t, _nav_cmd_time,
    _nav_vel_filt, _nav_* config (cmd_prob, force, fixed_cmd, *_range, cmd_scale, axis_prob, axis_all,
    still_prob, resample_s, switch_prob, vel_filter_s, lin/yaw_sigma), _k2n_* (post_prob, abandon_prob,
    decided, left, abandon_left, delay_s, kick_dist, kick_speed), _kick_to_nav_rate/_dist,
    _reward_nav_lin_w/_yaw_w, _reward_still_w, _still_foot_w, _still_settle_s
  call sites in the env (unchanged): reset (_reset_nav_mode), step update (_update_nav_cmd),
    reward (_cache_nav_reward), obs/done gates (_nav_active); set_nav_mode is public (eval, transitions)
  diag names: nav_frac, reward_nav_lin/yaw, reward_still, still_pen_raw, nav_steps, nav_lin_err, nav_yaw_err(_raw)
RNG order is the legacy order: the bodies are moved verbatim (self -> env).
"""
import torch

import util.torch_util as torch_util
from envs.soccer.tasks.base import Task


def _env_mod():
    import envs.soccer.task_soccer_env as m  # lazy: avoids a circular import
    return m


class NavTask(Task):
    def __init__(self, env):
        self._env = env

    # Task interface: nav has no extra obs block; its hooks are the legacy methods below
    def obs_block(self):
        return None

    def reset(self, env_ids):
        return self._reset_nav_mode(env_ids)

    def done(self, *args, **kwargs):
        return None

    def diag(self, *args, **kwargs):
        return None

    def active_mask(self):
        return self._env._nav_mode

    def _nav_active(self):
        env = self._env
        return env._nav_cmd_prob > 0.0 or env._nav_force is not None

    def _reset_nav_mode(self, env_ids):
        """Draw the episode mode (navigate vs kick) and, for navigation, a
        fresh command with the ball parked far away. Called after _reset_ball
        and before the history refill, so the refilled frames carry the mode."""
        env = self._env
        if (not env._nav_active() or len(env_ids) == 0):
            env._nav_mode[env_ids] = False
            return
        if (env._nav_force is not None):
            nav = torch.full([len(env_ids)], bool(env._nav_force), device=env._device, dtype=torch.bool)
        else:
            nav = torch.rand([len(env_ids)], device=env._device) < env._nav_cmd_prob
        env._nav_mode[env_ids] = nav
        env._nav_vel_filt[env_ids] = 0.0
        nav_ids = env_ids[nav]
        if (len(nav_ids) > 0):
            env._reset_ball(nav_ids, near=False)
            env._resample_nav_cmd(nav_ids)
            if (env._nav_cmd_motion_prob > 0.0 and env._nav_force is None and env._nav_fixed_cmd is None):
                self._nav_cmd_from_motion(nav_ids)
        return

    def _nav_cmd_from_motion(self, env_ids):
        """With prob nav_cmd_motion_prob the command just drawn becomes the root velocity the robot starts with
        (from the reference clip); starts that are nearly still keep the drawn command."""
        env = self._env
        char_id = env._get_char_id()
        heading_inv = torch_util.calc_heading_quat_inv(env._engine.get_root_rot(char_id)[env_ids])
        v = torch_util.quat_rotate(heading_inv, env._engine.get_root_vel(char_id)[env_ids])[:, 0:2]
        wz = env._engine.get_root_ang_vel(char_id)[env_ids, 2]
        cmd = torch.stack([v[:, 0].clamp(*env._nav_vx_range), v[:, 1].clamp(*env._nav_vy_range),
                           wz.clamp(*env._nav_yaw_range)], dim=-1)
        moving = (torch.linalg.norm(v, dim=-1) > 0.15) | (wz.abs() > 0.3)
        take = moving & (torch.rand([len(env_ids)], device=env._device) < env._nav_cmd_motion_prob)
        env._nav_cmd[env_ids[take]] = cmd[take]
        return

    def _resample_nav_cmd(self, env_ids):
        env = self._env
        n = len(env_ids)
        if (env._nav_fixed_cmd is not None):
            cmd = torch.as_tensor(env._nav_fixed_cmd, device=env._device, dtype=torch.float)
            cmd = cmd.reshape(-1, 3).expand(n, 3).clone()
        else:
            u = torch.rand([n, 3], device=env._device)
            lo = torch.tensor([env._nav_vx_range[0], env._nav_vy_range[0], env._nav_yaw_range[0]],
                              device=env._device)
            hi = torch.tensor([env._nav_vx_range[1], env._nav_vy_range[1], env._nav_yaw_range[1]],
                              device=env._device)
            cmd = (lo + u * (hi - lo)) * env._nav_cmd_scale
            if (env._nav_axis_prob > 0.0):
                axis = torch.rand([n], device=env._device) < env._nav_axis_prob
                kind = torch.randint(0, 4 if env._nav_axis_all else 2, [n], device=env._device)
                back = kind == 0
                mag = 0.1 + 0.9 * torch.rand([n], device=env._device)
                sgn = torch.where(torch.rand([n], device=env._device) < 0.5, -1.0, 1.0)
                cmd[axis, 2] = 0.0
                cmd[axis & back, 0] = -mag[axis & back] * abs(env._nav_vx_range[0]) * env._nav_cmd_scale
                cmd[axis & back, 1] = 0.0
                lat = axis & (kind == 1)
                cmd[lat, 0] = 0.0
                cmd[lat, 1] = sgn[lat] * mag[lat] * env._nav_vy_range[1] * env._nav_cmd_scale
                fwd = axis & (kind == 2)
                cmd[fwd, 0] = mag[fwd] * env._nav_vx_range[1] * env._nav_cmd_scale
                cmd[fwd, 1] = 0.0
                yaw = axis & (kind == 3)
                cmd[yaw, 0] = 0.0
                cmd[yaw, 1] = 0.0
                cmd[yaw, 2] = sgn[yaw] * mag[yaw] * env._nav_yaw_range[1] * env._nav_cmd_scale
            still = torch.rand([n], device=env._device) < env._nav_still_prob
            cmd[still] = 0.0
        env._nav_cmd[env_ids] = cmd
        env._nav_cmd_set_t[env_ids] = env._time_buf[env_ids]
        lo_t, hi_t = env._nav_resample_s
        env._nav_cmd_time[env_ids] = env._time_buf[env_ids] + lo_t \
            + (hi_t - lo_t) * torch.rand([n], device=env._device)
        return

    def _update_nav_cmd(self):
        """Command resampling; on a resample a nav episode may hand over to
        kick mode (nav -> kick transition), with the ball placed near."""
        env = self._env
        if (env._kick_to_nav_rate > 0.0 and env._nav_force is None):
            # kick -> nav mid-episode (per second rate), robot state kept
            p_step = env._kick_to_nav_rate * env._engine.get_timestep()
            k2n = torch.logical_and(~env._nonkick_mode(), torch.rand([env.get_num_envs()], device=env._device) < p_step)
            if (env._kick_to_nav_dist > 0.0):
                # only near the ball: the far-ball chase must not be cut short
                root_xy = env._engine.get_root_pos(env._get_char_id())[:, 0:2]
                k2n = torch.logical_and(k2n, torch.linalg.norm(env._get_ball_pos()[:, 0:2] - root_xy, dim=-1)
                                        < env._kick_to_nav_dist)
            k2n_ids = k2n.nonzero(as_tuple=False).flatten()
            if (len(k2n_ids) > 0):
                env.set_nav_mode(k2n_ids, True)
        if ((env._k2n_post_prob > 0.0 or env._k2n_abandon_prob > 0.0) and env._nav_force is None):
            env._update_k2n_events()
        due = torch.logical_and(env._nav_mode, env._time_buf >= env._nav_cmd_time)
        ids = due.nonzero(as_tuple=False).flatten()
        if (len(ids) == 0):
            return
        if (env._nav_switch_prob > 0.0 and env._nav_force is None):
            sw = torch.rand([len(ids)], device=env._device) < env._nav_switch_prob
            sw_ids = ids[sw]
            ids = ids[~sw]
            if (len(sw_ids) > 0):
                env.set_nav_mode(sw_ids, False)
        if (len(ids) > 0):
            env._resample_nav_cmd(ids)
        return

    def _update_k2n_events(self):
        """Event-triggered kick -> nav hand-over (kick episodes only): the first real kick
        of the episode arms a delayed switch with prob k2n_post_prob; independently the chase
        may be abandoned at a random time. The robot state is kept."""
        env = self._env
        dt = env._engine.get_timestep()
        kick_mode = ~env._nonkick_mode()
        char_id = env._get_char_id()
        if (env._k2n_post_prob > 0.0):
            body = env._engine.get_body_pos(char_id)
            ball = env._get_ball_pos()
            fd = torch.stack([torch.linalg.norm(body[:, f, :] - ball, dim=-1) for f in env._foot_body_ids],
                             -1).min(-1).values
            sp = torch.linalg.norm(env._engine.get_root_vel(env._get_ball_id())[:, 0:2], dim=-1)
            kicked = kick_mode & ~env._k2n_decided & (fd < env._k2n_kick_dist) & (sp > env._k2n_kick_speed)
            k_ids = kicked.nonzero(as_tuple=False).flatten()
            if (len(k_ids) > 0):
                env._k2n_decided[k_ids] = True
                lo_d, hi_d = env._k2n_delay_s
                delay = lo_d + (hi_d - lo_d) * torch.rand([len(k_ids)], device=env._device)
                take = torch.rand([len(k_ids)], device=env._device) < env._k2n_post_prob
                env._k2n_left[k_ids] = torch.where(take, delay, torch.full_like(delay, float("inf")))
        env._k2n_left -= dt
        env._k2n_abandon_left -= dt
        fire = kick_mode & ((env._k2n_left <= 0.0) | (env._k2n_abandon_left <= 0.0))
        f_ids = fire.nonzero(as_tuple=False).flatten()
        if (len(f_ids) > 0):
            env.set_nav_mode(f_ids, True)
        return

    def set_nav_mode(self, env_ids, nav):
        """Mid-episode mode switch (training transitions and evaluation):
        kick mode gets a ball placed near, nav mode parks it far and draws a
        command. The robot keeps its state; the histories roll on."""
        env = self._env
        if (len(env_ids) == 0):
            return
        env._nav_mode[env_ids] = bool(nav)
        env._reset_ball(env_ids, near=not nav)
        if (nav):
            env._resample_nav_cmd(env_ids)
        if (env._virtual_perception):
            env._reset_perception(env_ids)
        char_id = env._get_char_id()
        env._stagnation_anchor_pos[env_ids] = env._engine.get_root_pos(char_id)[env_ids]
        env._stagnation_anchor_time[env_ids] = env._time_buf[env_ids]
        env._record_reset_prev_states(env_ids)
        return

    @staticmethod
    def _nav_progress(cmd, vel):
        """Share of the commanded planar speed reached along the commanded direction, in [0, 1]: linear from
        standing still (0), where the Gaussian of the error is flat. Stop commands (|cmd| <= 0.05 m/s) give 0."""
        c2 = torch.sum(torch.square(cmd), dim=-1)
        share = torch.sum(cmd * vel, dim=-1) / torch.clamp(c2, min=1e-6)
        return torch.where(c2 > 0.05 ** 2, torch.clamp(share, 0.0, 1.0), torch.zeros_like(share))

    def _cache_nav_reward(self):
        """Velocity tracking reward of nav episodes (heading-frame planar
        velocity and yaw rate); replaces the kick task reward there."""
        env = self._env
        char_id = env._get_char_id()
        root_rot = env._engine.get_root_rot(char_id)
        root_vel = env._engine.get_root_vel(char_id)
        wz = env._engine.get_root_ang_vel(char_id)[:, 2]
        heading_inv = torch_util.calc_heading_quat_inv(root_rot)
        v_local = torch_util.quat_rotate(heading_inv, root_vel)[:, 0:2]
        raw_v_local = v_local
        raw_yaw_err = env._nav_cmd[:, 2] - wz
        if (env._nav_vel_filter_s > 0.0):
            alpha = min(1.0, env._engine.get_timestep() / env._nav_vel_filter_s)
            vel = torch.cat([v_local, wz.unsqueeze(-1)], dim=-1)
            env._nav_vel_filt.mul_(1.0 - alpha).add_(alpha * vel)
            v_local = env._nav_vel_filt[:, 0:2]
            wz = env._nav_vel_filt[:, 2]
        lin_err2 = torch.sum(torch.square(env._nav_cmd[:, 0:2] - v_local), dim=-1)
        yaw_err = env._nav_cmd[:, 2] - wz
        lin_r = torch.exp(-lin_err2 / env._nav_lin_sigma)
        yaw_r = torch.exp(-torch.square(yaw_err) / env._nav_yaw_sigma)
        nav_r = env._reward_nav_lin_w * lin_r + env._reward_nav_yaw_w * yaw_r
        if (env._reward_nav_prog_w > 0.0):
            prog_r = self._nav_progress(env._nav_cmd[:, 0:2], v_local)
            nav_r = nav_r + env._reward_nav_prog_w * prog_r
            env._diag.add_mean("reward_nav_prog", env._nav_mode.float() * env._reward_nav_prog_w * prog_r)
        if (env._reward_nav_yaw_prog_w > 0.0):
            yaw_prog_r = self._nav_progress(env._nav_cmd[:, 2:3], wz.unsqueeze(-1))
            nav_r = nav_r + env._reward_nav_yaw_prog_w * yaw_prog_r
            env._diag.add_mean("reward_nav_yaw_prog", env._nav_mode.float() * env._reward_nav_yaw_prog_w * yaw_prog_r)
        # stop-command penalty; always computed so the raw value reaches the diag log at weight 0
        still_pen = env._stop_task.penalty(char_id, raw_v_local)
        nav_r = nav_r + env._reward_still_w * still_pen
        nav = env._nav_mode
        env._task_reward_buf[:] = torch.where(nav, nav_r, env._task_reward_buf)
        navf = nav.float()
        d = env._diag
        d.add_mean("nav_frac", navf)
        d.add_mean("reward_nav_lin", navf * env._reward_nav_lin_w * lin_r)
        d.add_mean("reward_nav_yaw", navf * env._reward_nav_yaw_w * yaw_r)
        d.add_mean("reward_still", navf * env._reward_still_w * still_pen)
        d.add_mean("still_pen_raw", navf * still_pen)
        d.add_sum("nav_steps", navf)
        d.add_sum("nav_lin_err", navf * torch.sqrt(lin_err2))
        d.add_sum("nav_yaw_err", navf * torch.abs(yaw_err))
        d.add_sum("nav_yaw_err_raw", navf * torch.abs(raw_yaw_err))
        return
