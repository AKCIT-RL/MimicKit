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

import numpy as np
import torch

import envs.base_env as base_env
import envs.multi_body as multi_body
import envs.steering.steering_reward as steering_reward
import envs.steering.task_steering_meas_env as task_steering_meas_env
import util.torch_util as torch_util


class TaskSteeringMultiEnv(multi_body.MultiBodyMixin, task_steering_meas_env.TaskSteeringMeasEnv):

    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        assert not env_config.get("gait_clock", False), "gait_clock nao suportado com varios corpos"
        assert env_config.get("disc_obs_table3", False), "o estilo unico usa disc_obs_table3"
        self._init_bodies(env_config, num_envs, device)
        # por corpo, desde o ultimo log: episodios, quedas, |erro de velocidade|, juntas no limite
        # de torque, passos
        self._mb_stats = torch.zeros([len(self._body_set["bodies"]), 5], device=device, dtype=torch.float)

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

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)
        low, high = self._read_body_limits()
        self._soft_dof_low = low + self._joint_limit_margin
        self._soft_dof_high = high - self._joint_limit_margin
        return

    # ----------------------------------------------------------------------- obs

    def get_mirror_task_key(self):
        return "TaskSteeringMeasEnv"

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
        sole_z, cp_vel = multi_body.corner_state(f_pos, f_rot, f_vel, f_ang, self._mb_corners)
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
