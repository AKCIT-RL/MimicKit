"""Partes comuns dos envs com um corpo diferente por env (docs/multirobo/00-plano-validacao.md).

O env i usa o corpo `bodies[i % n]` do conjunto `body_set`. MultiBodyMixin vem ANTES da classe da tarefa
na heranca e cuida do que nao depende da tarefa: medidas por env, escala da acao da referencia, limites do
corpo, reset com a raiz escalada, estilo com comprimentos / s e a descricao do corpo na obs.
Usado por steering/task_steering_multi_env.py (andar) e soccer/task_soccer_multi_env.py (chutar).
"""

import copy
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import torch

import envs.base_env as base_env
import envs.state_trace as state_trace
import envs.steering.steering_util as steering_util
import util.torch_util as torch_util

DESC_CLIP = 3.0


def load_body_set(path):
    """Conjunto de corpos. Um arquivo com "base_set" e "repeat" ({nome: vezes no total}) repete corpos de outro
    conjunto, para dar mais ambientes a eles; as copias vao para o fim e os primeiros indices nao mudam."""
    with open(path) as f:
        out = json.load(f)
    if ("base_set" in out):
        repeat = out["repeat"]
        out = load_body_set(out["base_set"])
        by_name = {b["name"]: b for b in out["bodies"]}
        for k in range(1, max(repeat.values())):
            out["bodies"] = out["bodies"] + [by_name[n] for n, times in repeat.items() if k < times]
    return out


def unique_bodies(bodies):
    """(corpos sem as copias, indice de cada corpo nessa lista)."""
    names = list(dict.fromkeys(b["name"] for b in bodies))
    first = {}
    for b in bodies:
        first.setdefault(b["name"], b)
    return [first[n] for n in names], np.array([names.index(b["name"]) for b in bodies])


def read_action_range(path, joint_names):
    """Alcance de referencia por junta (contrato, action_range_ref), na ordem de joint_names; lados iguais."""
    with open(path) as f:
        ref = json.load(f)["action_range_ref"]
    kinds = [n.replace("left_", "").replace("right_", "").replace("_joint", "") for n in joint_names]
    return np.array([ref[k] for k in kinds], dtype=np.float32)


def desc_matrix(bodies):
    keys = list(bodies[0]["desc"].keys())
    for b in bodies:
        assert list(b["desc"].keys()) == keys, "descricao de {} fora de ordem".format(b["name"])
    return np.array([[b["desc"][k] for k in keys] for b in bodies], dtype=np.float64)


def normalize_desc(desc, ref):
    """z-score com media/desvio de ref, cortado em +-DESC_CLIP. Colunas quase constantes em ref
    usam desvio minimo 0.02 (as grandezas ja sao adimensionais, de ordem 0.1 a 1)."""
    z = (desc - ref.mean(axis=0)) / np.maximum(ref.std(axis=0), 0.02)
    return np.clip(z, -DESC_CLIP, DESC_CLIP)


def read_kinematics(char_file):
    """(translacao local de cada corpo [J, 3], eixo de cada junta [J-1, 3], nomes), ordem do MJCF."""
    trans, axes, names = [], [], []

    def visit(node):
        names.append(node.get("name"))
        trans.append([float(v) for v in node.get("pos", "0 0 0").split()])
        assert node.get("quat") is None and node.get("euler") is None, "frame canonico nao gira"
        joints = node.findall("joint")
        if (len(names) > 1):
            assert len(joints) == 1, "um hinge por corpo"
            axes.append([float(v) for v in joints[0].get("axis").split()])
        for child in node.findall("body"):
            visit(child)

    visit(ET.parse(char_file).getroot().find("worldbody").find("body"))
    axes = np.array(axes)
    return np.array(trans), axes / np.linalg.norm(axes, axis=-1, keepdims=True), names


def fk(kin_model, local_trans, axis, root_pos, root_rot, dof_pos):
    """Cinematica direta com medidas por env: local_trans [N, J, 3], axis [N, D, 3]."""
    model = copy.copy(kin_model)
    model._local_translation = local_trans.transpose(0, 1)      # indexado por junta -> [N, 3]
    joint_rot = torch_util.axis_angle_to_quat(axis, dof_pos)
    return model.forward_kinematics(root_pos, root_rot, joint_rot)


def lowest_corner(foot_pos, foot_rot, corners):
    """z do canto mais baixo de cada pe, [N, F]; corners [N, K, 3]."""
    return corner_state(foot_pos, foot_rot, None, None, corners)[0]


def corner_state(foot_pos, foot_rot, foot_vel, foot_ang_vel, corners):
    """steering_util.compute_sole_contact_state com cantos por env ([N, K, 3])."""
    n, f, k = foot_pos.shape[0], foot_pos.shape[1], corners.shape[1]
    r = torch_util.quat_rotate(foot_rot.unsqueeze(-2).expand(n, f, k, 4),
                               corners.unsqueeze(1).expand(n, f, k, 3))
    sole_z, idx = torch.min(foot_pos[..., 2:3] + r[..., 2], dim=-1)
    if (foot_vel is None):
        return sole_z, None
    r_low = torch.gather(r, 2, idx[..., None, None].expand(n, f, 1, 3)).squeeze(2)
    v = foot_vel + torch.cross(foot_ang_vel, r_low, dim=-1)
    return sole_z, v[..., 0:2]


class MultiBodyMixin:

    def _init_bodies(self, env_config, num_envs, device):
        """Medidas por env; chamar antes do __init__ da classe da tarefa."""
        self._body_set = load_body_set(env_config["body_set"])
        bodies = self._body_set["bodies"]
        assert num_envs >= len(bodies), "{} envs < {} corpos".format(num_envs, len(bodies))
        ref = [b for b in load_body_set(env_config["desc_norm_set"])["bodies"]]
        self._ref_body = next(b for b in ref if b["char_file"] == env_config["char_file"])

        self._action_range_contract = env_config.get("action_range_contract", "")   # vazio: limites do corpo de referencia

        ids = np.arange(num_envs) % len(bodies)
        self._body_ids_np = ids
        self._env_body = torch.as_tensor(ids, device=device, dtype=torch.long)
        pick = lambda x: torch.as_tensor(np.asarray(x)[ids], device=device, dtype=torch.float)

        kin = [read_kinematics(b["char_file"]) for b in bodies]
        ref_trans, ref_axis, ref_names = read_kinematics(env_config["char_file"])
        for b, k in zip(bodies, kin):
            assert k[2] == ref_names, "ordem dos corpos de {} difere da referencia".format(b["name"])
        self._mb_trans, self._mb_axis = pick([k[0] for k in kin]), pick([k[1] for k in kin])
        self._ref_trans = torch.as_tensor(ref_trans, device=device, dtype=torch.float)
        self._ref_axis = torch.as_tensor(ref_axis, device=device, dtype=torch.float)

        corners = lambda b: steering_util.build_foot_box_corners(b["foot_half"], b["foot_pos"]).cpu().numpy()
        self._mb_corners = pick([corners(b) for b in bodies])
        self._ref_corners = torch.as_tensor(corners(self._ref_body), device=device, dtype=torch.float)
        self._mb_scale = pick([b["leg"] / self._ref_body["leg"] for b in bodies])
        # false: recompensa com os numeros do corpo de referencia para todos (versao "Sem normalizar", H1)
        self._reward_body_scale = bool(env_config.get("reward_body_scale", True))
        # desc_body: politica treinada num corpo so. A descricao dela foi constante no treino; noutro corpo
        # ela seria uma entrada nunca vista, entao fica a do corpo de treino (nome em desc_norm_set)
        desc_body = env_config.get("desc_body", None)
        described = bodies if desc_body is None else [next(b for b in ref if b["name"] == desc_body)] * len(bodies)
        self._mb_desc = pick(normalize_desc(desc_matrix(described), desc_matrix(ref)))
        self._mb_foot_ids = [ref_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self._mb_pick = pick
        return

    # -------------------------------------------------------------------- videos

    _trace = None

    def set_mode(self, mode):
        super().set_mode(mode)
        out_dir = os.environ.get("MR_TRACE_DIR", "")
        if (not out_dir):
            return
        if (self._trace is None):
            bodies = unique_bodies(self._body_set["bodies"])[0]     # um video por corpo; as copias ficam no fim
            self._trace = state_trace.StateTrace(out_dir, [b["name"] for b in bodies],
                                                 [b["char_file"] for b in bodies], self._engine.get_timestep())
        if (mode == base_env.EnvMode.TEST):
            self._trace.start()
        else:
            self._trace.stop()
        return

    def step(self, action):
        out = super().step(action)
        if (self._trace is not None):
            e, c = self._engine, self._get_char_id()
            vals = {"root_pos": e.get_root_pos(c), "root_rot": e.get_root_rot(c), "dof_pos": e.get_dof_pos(c),
                    "root_vel": e.get_root_vel(c), "done": self._done_buf}
            if (hasattr(self, "_tar_dir") and hasattr(self, "_tar_speed")):
                vals["tar_vel"] = self._tar_dir[..., 0:2] * self._tar_speed.unsqueeze(-1)
            if (getattr(self, "_ball_id", None) is not None):
                vals["ball_pos"] = e.get_root_pos(self._ball_id)
                vals["goal_pos"] = self._goal_pos
            self._trace.add(vals)
        return out

    # ------------------------------------------------------------------- limites

    def _build_action_bounds_pos(self, dof_low, dof_high):
        # o env 0 pode ser qualquer corpo: a escala da politica vem da referencia
        low, high = self._read_ref_limits()
        assert low.shape == np.asarray(dof_low).shape
        return super()._build_action_bounds_pos(low, high)

    def _read_ref_limits(self):
        lim, names = [], []
        root = ET.parse(self._ref_body["char_file"]).getroot().find("worldbody")
        for joint in root.iter("joint"):
            if (joint.get("range") is not None):
                lim.append([float(v) for v in joint.get("range").split()])
                names.append(joint.get("name"))
        if (self._action_range_contract):
            half = read_action_range(self._action_range_contract, names)
            return -half, half
        lim = np.array(lim, dtype=np.float32)
        return lim[:, 0], lim[:, 1]

    def _read_body_limits(self):
        """Corte da acao e limite de torque por env; devolve os limites das juntas (baixo, alto), [N, D]."""
        char_id = self._get_char_id()
        n = len(self._body_set["bodies"])
        lims = [self._engine.get_obj_dof_limits(e, char_id) for e in range(n)]
        bounds = [super(MultiBodyMixin, self)._build_action_bounds_pos(np.asarray(lo), np.asarray(hi))
                  for lo, hi in lims]
        self._action_bound_low = self._mb_pick([b[0] for b in bounds])
        self._action_bound_high = self._mb_pick([b[1] for b in bounds])
        self._mb_torque_lim = self._mb_pick([self._engine.get_obj_torque_limits(e, char_id) for e in range(n)])
        return self._mb_pick([np.asarray(lo) for lo, _ in lims]), self._mb_pick([np.asarray(hi) for _, hi in lims])

    # --------------------------------------------------------------------- reset

    def _reset_char_rigid_body_state(self, env_ids):
        char_id = self._get_char_id()
        body_pos, body_rot = fk(self._kin_char_model, self._mb_trans[env_ids], self._mb_axis[env_ids],
                                self._engine.get_root_pos(char_id)[env_ids],
                                self._engine.get_root_rot(char_id)[env_ids],
                                self._engine.get_dof_pos(char_id)[env_ids])
        self._engine.set_body_pos(env_ids, char_id, body_pos)
        self._engine.set_body_rot(env_ids, char_id, body_rot)
        return

    def _scaled_root(self, env_ids):
        """Raiz de referencia levada ao corpo do env: xy e velocidade x s, e z tal que o canto mais
        baixo dos pes fique a s vezes a altura que tem no corpo de referencia."""
        pos, rot, dof = self._ref_root_pos[env_ids], self._ref_root_rot[env_ids], self._ref_dof_pos[env_ids]
        n, s = pos.shape[0], self._mb_scale[env_ids]

        def low(trans, axis, corners):
            bp, br = fk(self._kin_char_model, trans, axis, pos, rot, dof)
            return lowest_corner(bp[:, self._mb_foot_ids], br[:, self._mb_foot_ids], corners).amin(dim=-1)

        ref_low = low(self._ref_trans.expand(n, -1, -1), self._ref_axis.expand(n, -1, -1),
                      self._ref_corners.expand(n, -1, -1))
        env_low = low(self._mb_trans[env_ids], self._mb_axis[env_ids], self._mb_corners[env_ids])
        out = pos * s.unsqueeze(-1)
        out[:, 2] = pos[:, 2] + s * ref_low - env_low
        return out, self._ref_root_vel[env_ids] * s.unsqueeze(-1)

    def _ref_state_init(self, env_ids):
        if (len(env_ids) == 0):
            return
        pos, vel = self._ref_root_pos[env_ids].clone(), self._ref_root_vel[env_ids].clone()
        self._ref_root_pos[env_ids], self._ref_root_vel[env_ids] = self._scaled_root(env_ids)
        try:
            super()._ref_state_init(env_ids)
        finally:
            self._ref_root_pos[env_ids], self._ref_root_vel[env_ids] = pos, vel
        return

    # -------------------------------------------------------------------- estilo

    def _update_disc_hist(self):
        # amp_env._update_disc_hist com os tres comprimentos divididos por s; o resto e angulo
        if (not self._reward_body_scale):
            return super()._update_disc_hist()
        char_id, e = self._get_char_id(), self._engine
        inv = (1.0 / self._mb_scale).unsqueeze(-1)
        self._disc_hist_root_pos.push(e.get_root_pos(char_id) * inv)
        self._disc_hist_root_rot.push(e.get_root_rot(char_id))
        self._disc_hist_root_vel.push(e.get_root_vel(char_id) * inv)
        self._disc_hist_root_ang_vel.push(e.get_root_ang_vel(char_id))
        self._disc_hist_dof_vel.push(e.get_dof_vel(char_id))
        self._disc_hist_body_pos.push(e.get_body_pos(char_id) * inv.unsqueeze(-1))
        self._disc_hist_joint_rot.push(self._kin_char_model.dof_to_rot(e.get_dof_pos(char_id)))
        return

    def _reset_disc_hist(self, env_ids):
        super()._reset_disc_hist(env_ids)
        if (not self._reward_body_scale):
            # o historico inicial vem do movimento, no tamanho da referencia, e o robo comeca com a raiz x s:
            # sem isto haveria um salto de posicao nos primeiros passos
            for hist in (self._disc_hist_root_pos, self._disc_hist_root_vel, self._disc_hist_body_pos):
                val = hist.get_all()[env_ids]
                hist.fill(env_ids, val * self._mb_scale[env_ids].view([-1] + [1] * (val.dim() - 1)))
        return

    # ----------------------------------------------------------------------- obs

    def get_static_obs_dim(self):
        return self._mb_desc.shape[1]

    def _compute_obs(self, env_ids=None):
        desc = self._mb_desc if env_ids is None else self._mb_desc[env_ids]
        return torch.cat([super()._compute_obs(env_ids), desc], dim=-1)

    def _compute_critic_obs(self):
        return torch.cat([super()._compute_critic_obs(), self._mb_desc], dim=-1)
