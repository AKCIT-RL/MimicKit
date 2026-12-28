"""TaskSteeringMeasEnv com um corpo diferente por env (docs/multirobo/00-plano-validacao.md).

O env i usa o corpo `bodies[i % n]` do conjunto `body_set` (tools/multirobo/make_bodies.py).
Todos os corpos tem as mesmas 21 juntas, na mesma ordem e com os frames alinhados na pose zero,
entao obs, acao e movimentos sao os mesmos; so mudam as medidas do corpo:

  acao        a escala da politica (action_space) vem SEMPRE do corpo de referencia (`char_file`);
              o corte e a penalidade de limite usam os limites do corpo do env
  movimentos  do corpo de referencia; no reset, posicao e velocidade da raiz sao multiplicadas por
              s = perna do corpo / perna da referencia e o pe fica na altura correspondente
  estilo      o discriminador ve comprimentos divididos por s (um unico estilo para todos)
  recompensa  mesmos termos e pesos; distancias entre os pes divididas por s
  obs         [frame | historico | descricao do corpo]; a descricao tambem vai para o critico

A descricao e normalizada com media/desvio de `desc_norm_set` (corpos de TREINO), fixos: um corpo
nunca visto usa as mesmas constantes, sem depender do normalizador que corre durante o treino.
"""

import copy
import json
import xml.etree.ElementTree as ET

import numpy as np
import torch

import envs.base_env as base_env
import envs.steering.steering_reward as steering_reward
import envs.steering.steering_util as steering_util
import envs.steering.task_steering_meas_env as task_steering_meas_env
import util.torch_util as torch_util

DESC_CLIP = 3.0


def load_body_set(path):
    with open(path) as f:
        return json.load(f)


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


class TaskSteeringMultiEnv(task_steering_meas_env.TaskSteeringMeasEnv):

    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        self._body_set = load_body_set(env_config["body_set"])
        bodies = self._body_set["bodies"]
        assert num_envs >= len(bodies), "{} envs < {} corpos".format(num_envs, len(bodies))
        assert not env_config.get("gait_clock", False), "gait_clock nao suportado com varios corpos"
        assert env_config.get("disc_obs_table3", False), "o estilo unico usa disc_obs_table3"
        ref = [b for b in load_body_set(env_config["desc_norm_set"])["bodies"]]
        self._ref_body = next(b for b in ref if b["char_file"] == env_config["char_file"])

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
        self._mb_desc = pick(normalize_desc(desc_matrix(bodies), desc_matrix(ref)))
        self._mb_foot_ids = [ref_names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

        # por corpo, desde o ultimo log: episodios, quedas, |erro de velocidade|, juntas no limite
        # de torque, passos
        self._mb_stats = torch.zeros([len(bodies), 5], device=device, dtype=torch.float)

        super().__init__(env_config=env_config, engine_config=engine_config, num_envs=num_envs,
                         device=device, visualize=visualize, record_video=record_video)
        return

    _push_active = False

    # ---------------------------------------------------------------- construcao

    def _build_env(self, env_id, config):
        body = self._body_set["bodies"][self._body_ids_np[env_id]]
        orig = self._init_root_pos
        self._init_root_pos = orig.clone()
        self._init_root_pos[2] = body["stand_height"]
        # Isaac Lab: massas e atrito por env so existem com o sim pronto (ver _apply_dr_runtime)
        dr = self._dr_enabled
        self._dr_enabled = dr and self._engine.supports_build_time_props()
        try:
            super()._build_env(env_id, dict(config, char_file=body["char_file"]))
        finally:
            self._init_root_pos, self._dr_enabled = orig, dr
        return

    def _apply_push(self):
        """Como na classe base, mas o Isaac Lab guarda a forca ate ser trocada: ao fim do empurrao e
        preciso escrever um zero (mesmo cuidado de task_soccer_env)."""
        active = bool(torch.any(self._push_force_b != 0.0))
        if (active or self._push_active):
            char_id = self._get_char_id()
            rot = self._engine.get_root_rot(char_id)
            f = torch_util.quat_rotate(rot, self._push_force_b) * self._push_impulse_scale
            t = torch_util.quat_rotate(rot, self._push_torque_b) * self._push_impulse_scale
            self._engine.set_body_wrench(None, char_id, 0, f, t)
        self._push_active = active
        return

    def _apply_dr_runtime(self):
        if (not self._engine.supports_build_time_props()):
            for env_id in range(self.get_num_envs()):       # mesma ordem de sorteio da construcao
                self._randomize_env_props(env_id)
        super()._apply_dr_runtime()
        return

    def _build_action_bounds_pos(self, dof_low, dof_high):
        # o env 0 pode ser qualquer corpo: a escala da politica vem da referencia
        low, high = self._read_ref_limits()
        assert low.shape == np.asarray(dof_low).shape
        return super()._build_action_bounds_pos(low, high)

    def _read_ref_limits(self):
        lim = []
        root = ET.parse(self._ref_body["char_file"]).getroot().find("worldbody")
        for joint in root.iter("joint"):
            if (joint.get("range") is not None):
                lim.append([float(v) for v in joint.get("range").split()])
        lim = np.array(lim, dtype=np.float32)
        return lim[:, 0], lim[:, 1]

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)
        char_id = self._get_char_id()
        n = len(self._body_set["bodies"])
        lims = [self._engine.get_obj_dof_limits(e, char_id) for e in range(n)]
        bounds = [super(TaskSteeringMultiEnv, self)._build_action_bounds_pos(np.asarray(lo), np.asarray(hi))
                  for lo, hi in lims]
        pick = lambda x: torch.as_tensor(np.stack(x)[self._body_ids_np], device=self._device, dtype=torch.float)
        self._action_bound_low = pick([b[0] for b in bounds])
        self._action_bound_high = pick([b[1] for b in bounds])
        self._mb_torque_lim = pick([self._engine.get_obj_torque_limits(e, char_id) for e in range(n)])
        self._soft_dof_low = pick([np.asarray(lo) for lo, _ in lims]) + self._joint_limit_margin
        self._soft_dof_high = pick([np.asarray(hi) for _, hi in lims]) - self._joint_limit_margin
        return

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

    # ----------------------------------------------------------------------- obs

    def get_mirror_task_key(self):
        return "TaskSteeringMeasEnv"

    def get_static_obs_dim(self):
        return self._mb_desc.shape[1]

    def _compute_obs(self, env_ids=None):
        desc = self._mb_desc if env_ids is None else self._mb_desc[env_ids]
        return torch.cat([super()._compute_obs(env_ids), desc], dim=-1)

    def _compute_critic_obs(self):
        return torch.cat([super()._compute_critic_obs(), self._mb_desc], dim=-1)

    # ---------------------------------------------------------------- recompensa

    def _cache_aux_reward(self):
        """Os termos e pesos de TaskSteeringMeasEnv._cache_aux_reward, com tres medidas por corpo:
        distancias entre os pes / s, cantos da sola e limites de junta do corpo do env. Com s = 1 e o
        corpo de referencia os valores sao os mesmos (tests/unit/test_multi_body.py)."""
        e, char_id, rew = self._engine, self._get_char_id(), steering_reward
        assert not self._booster_terrain, "terreno booster nao suportado com varios corpos"
        feet = self._reward_foot_body_ids
        f_pos, f_rot = e.get_body_pos(char_id)[:, feet], e.get_body_rot(char_id)[:, feet]
        f_vel, f_ang = e.get_body_vel(char_id)[:, feet], e.get_body_ang_vel(char_id)[:, feet]
        s = self._mb_scale.unsqueeze(-1)
        left, right = f_pos[:, 0] / s, f_pos[:, 1] / s
        root_vel = e.get_root_vel(char_id)
        base_yaw = torch_util.quat_to_euler_xyz(e.get_root_rot(char_id))[..., 2]
        foot_yaw = torch_util.quat_to_euler_xyz(f_rot)[..., 2]
        # _prev_action ja guarda a_t aqui (ver a classe base)
        act_exc = rew.compute_joint_limit_penalty(self._prev_action, self._soft_dof_low, self._soft_dof_high)
        pos_exc = rew.compute_joint_limit_penalty(e.get_dof_pos(char_id), self._soft_dof_low, self._soft_dof_high)
        sole_z, cp_vel = corner_state(f_pos, f_rot, f_vel, f_ang, self._mb_corners)
        still = rew.compute_still_penalty(root_vel[..., 0:2], f_vel[..., 0:2], self._tar_speed,
                                          self._steering_still_speed, self._still_foot_w)
        if (self._still_settle_s > 0.0):
            still = still * ((self._time_buf - self._tar_set_time) >= self._still_settle_s)

        terms = {   # nome no log: (peso, valor)
            "foot_prox": (self._reward_foot_proximity_w,
                          rew.compute_foot_proximity_penalty(left, right, self._foot_proximity_min_dist)),
            "head_actrate": (self._reward_head_action_rate_w, self._head_act_rate_buf),
            "leg_actrate": (self._reward_leg_action_rate_w, self._leg_act_rate_buf),
            "joint_limit": (self._reward_joint_limit_w, act_exc if self._joint_limit_on_action else pos_exc),
            "base_accel": (self._reward_base_accel_w,
                           rew.compute_base_accel_penalty(root_vel, self._prev_root_vel, self._dt)),
            "collision": (self._reward_collision_w, rew.compute_collision_penalty(
                e.get_contact_forces(char_id), self._collision_body_ids, self._collision_force_thresh)),
            "feet_slip": (self._reward_feet_slip_w,
                          rew.compute_feet_slip_penalty(cp_vel, sole_z < self._feet_contact_height)),
            "feet_yawdiff": (self._reward_feet_yaw_diff_w, rew.compute_feet_yaw_diff_penalty(foot_yaw)),
            "feet_latdist": (self._reward_feet_lat_dist_w, rew.compute_feet_lateral_distance_penalty(
                base_yaw, left, right, self._feet_lat_dist_ref, self._feet_lat_dist_cap)),
            "hiproll_add": (self._reward_hip_roll_add_w, rew.compute_hip_roll_adduction_penalty(
                self._prev_action.index_select(-1, self._hip_roll_dof_ids), self._hip_roll_add_thresh)),
            "still": (self._reward_still_w, still),
        }
        # escrita no lugar: _update_info ja publicou a referencia deste buffer
        self._aux_reward_buf[:] = sum(w * v for w, v in terms.values())

        self._diag.step()
        for name, (w, v) in terms.items():
            self._diag.add_mean("rew_" + name, w * v)
            self._diag.add_mean("raw_" + name, v)
        return

    # ------------------------------------------------------------------ por corpo

    def _update_done(self):
        super()._update_done()
        done = self._done_buf
        char_id = self._get_char_id()
        v = torch.sum(self._engine.get_root_vel(char_id)[..., 0:2] * self._tar_dir, dim=-1)
        row = torch.stack([(done != base_env.DoneFlags.NULL.value).float(),
                           (done == base_env.DoneFlags.FAIL.value).float(),
                           torch.abs(v - self._tar_speed),
                           (torch.abs(self._engine.get_dof_forces(char_id))
                            >= 0.99 * self._mb_torque_lim).float().mean(dim=-1),
                           torch.ones_like(v)], dim=-1)
        self._mb_stats.index_add_(0, self._env_body, row)
        return

    def pop_body_stats(self):
        """{corpo: (episodios, quedas/episodio, erro medio de velocidade m/s, fracao das juntas no
        limite de torque)} desde a ultima chamada."""
        st = self._mb_stats.cpu().numpy().astype(np.float64)
        self._mb_stats.zero_()
        return {b["name"]: (r[0], r[1] / max(r[0], 1.0), r[2] / max(r[4], 1.0), r[3] / max(r[4], 1.0))
                for b, r in zip(self._body_set["bodies"], st)}

    def record_diagnostics(self):
        diags = super().record_diagnostics()
        stats = self.pop_body_stats()
        generated = [b["name"] for b in self._body_set["bodies"] if b["params"] is not None]
        for name, (_, fall, verr, sat) in stats.items():
            if (name not in generated):
                diags["fall_" + name], diags["verr_" + name], diags["tsat_" + name] = fall, verr, sat
        if (generated):
            falls = np.array([stats[n][1] for n in generated])
            diags["fall_gen"], diags["fall_gen_worst"] = falls.mean(), falls.max()
            diags["verr_gen"] = np.mean([stats[n][2] for n in generated])
            diags["tsat_gen"] = np.mean([stats[n][3] for n in generated])
        return diags
