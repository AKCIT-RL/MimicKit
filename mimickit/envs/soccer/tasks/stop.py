"""Stop task (zero nav command -> stand still), docs/t1/43, F3 passo 3.

The stop logic is not a separate env method: it is the stop-command penalty inside the nav velocity reward
(_cache_nav_reward -> NavTask). Moved here: the penalty block (feet velocity, compute_still_penalty, settle gate).
State stays on the env: _reward_still_w, _still_foot_w, _still_settle_s, _nav_cmd, _nav_cmd_set_t, _time_buf.
"""
import torch

from envs.soccer.tasks.base import Task


class StopTask(Task):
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
        return self._env._nav_mode

    def penalty(self, char_id, raw_v_local):
        env = self._env
        feet_v = env._engine.get_body_vel(char_id)[:, env._foot_body_ids, 0:2]
        from envs.soccer.task_soccer_env import compute_still_penalty
        still_pen = compute_still_penalty(raw_v_local, feet_v, env._nav_cmd, env._still_foot_w)
        settled = (env._time_buf - env._nav_cmd_set_t) >= env._still_settle_s
        return torch.where(settled, still_pen, torch.zeros_like(still_pen))
