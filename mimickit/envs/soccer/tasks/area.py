"""Area scenario of cow2 stage B (docs/t1/43), F3 passo 3.

Not a separate env method: the area logic is inline in the cow2 reward (_cache_cow2_reward-like body). Moved here:
the distance-scaled tolerance/sigma and the "robot still and in a good pose" predicate. Success/rest/respawn logic
stays in the cow2 body (it shares many local tensors; next step). State stays on the env (_cow2_area_*, _cow2_hit_*).
"""
import torch

import util.torch_util as torch_util
from envs.soccer.tasks.base import Task


class AreaTask(Task):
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

    def tolerance(self, P):
        """(d0, hit_d, sig): area radius and sigma grow with d0 = |P - ball0| (k = 0: constants)."""
        env = self._env
        d0 = torch.linalg.norm(P - env._cow2_ball0, dim=-1)
        hit_d = env._cow2_hit_dist + env._cow2_hit_k * d0
        sig = env._cow2_p_sigma + env._cow2_p_sigma_k * d0 if env._cow2_p_sigma_k > 0.0 else env._cow2_p_sigma
        return d0, hit_d, sig

    def robot_still(self, char_id, rspeed, root3):
        """(up_z, rstill): slow, torso upright, standing height, low trunk angular speed."""
        env = self._env
        rot = env._engine.get_root_rot(char_id)
        up_z = torch_util.quat_rotate(rot, torch.tensor([0.0, 0.0, 1.0], device=env._device).expand(rot.shape[0], 3))[:, 2]
        wnorm = torch.linalg.norm(env._engine.get_root_ang_vel(char_id), dim=-1)
        rstill = ((rspeed < env._cow2_still_speed) & (up_z >= env._cow2_area_tilt_cos)
                  & (root3[:, 2] >= env._cow2_area_min_h) & (wnorm < env._cow2_area_wmax))
        return up_z, rstill
