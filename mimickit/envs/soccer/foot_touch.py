"""O pe tocou a bola? Medida geometrica (avaliacao e, com kick_count_foot_box, contagem do treino): distancia da caixa do pe (de cada corpo) ao centro da bola.

A conta do treino (origem do pe a menos de kick_contact_dist = 0,20 m) nao ve o chute de bico: ponta do pe 0,12 m +
raio 0,11 m passam do limite. Entre dois passos (33 ms) o pe anda ate ~10 cm; por isso o caminho do pe e varrido
contra a bola andando como antes do toque.
"""
import torch

import util.torch_util as torch_util

MARGIN = 0.01       # m
SWEEP = 12          # subdivisoes do passo


def _in_box_frame(ball, pos, rot, box_c):
    """Centro da bola no referencial da caixa de cada pe: [n, pes, 3]."""
    rel = ball.unsqueeze(1) - pos
    return torch_util.quat_rotate(torch_util.quat_conjugate(rot), rel) - box_c.unsqueeze(1)


def swept_gap(ball0, vel0, pos0, rot0, pos1, rot1, box_c, box_h, dt):
    """Menor distancia (m) entre o centro da bola e a caixa do pe durante o passo; 0 = centro dentro da caixa."""
    a = _in_box_frame(ball0, pos0, rot0, box_c)
    b = _in_box_frame(ball0 + vel0 * dt, pos1, rot1, box_c)
    s = torch.linspace(0.0, 1.0, SWEEP + 1, device=ball0.device).view(-1, 1, 1, 1)
    r = a + s * (b - a)
    h = box_h.unsqueeze(1)
    gap = torch.linalg.norm(r - torch.maximum(torch.minimum(r, h), -h), dim=-1)
    return gap.amin(dim=(0, 2))


class FootTouch:
    def __init__(self, env):
        self.env, self.radius = env, float(env._ball_radius)
        self.dt = env._engine.get_timestep()
        self.gap = torch.full([env.get_num_envs()], 10.0, device=env._device)
        self.start()

    def _state(self):
        env, eng = self.env, self.env._engine
        ids, char, ball = env._foot_body_ids, env._get_char_id(), env._get_ball_id()
        return (eng.get_root_pos(ball).clone(), eng.get_root_vel(ball).clone(),
                eng.get_body_pos(char)[:, ids].clone(), eng.get_body_rot(char)[:, ids].clone())

    def start(self):
        """Chamar depois de cada reset."""
        self.prev = self._state()

    def step(self):
        """Chamar depois da fisica e antes do reset."""
        ball0, vel0, pos0, rot0 = self.prev
        cur = self._state()
        gap = swept_gap(ball0, vel0, pos0, rot0, cur[2], cur[3], self.env._foot_box_c, self.env._foot_box_h, self.dt)
        self.gap = torch.minimum(self.gap, gap)
        self.prev = cur

    def touched(self):
        return self.gap < self.radius + MARGIN
