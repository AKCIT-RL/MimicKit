"""TaskSoccerEnv com um corpo diferente por env (docs/multirobo/00-plano-validacao.md, etapa 2).

Mesmos termos e pesos da classe base. O que depende do corpo (comum em envs/multi_body.py) e, aqui:

  contato do chute   distancia centro do pe - bola: a da config + (ponta do pe do corpo - ponta do pe da
                     referencia); a bola e o campo tem o mesmo tamanho para todos
  altura minima      kick_contact_min_height x altura em pe do corpo / altura em pe da referencia
  face do pe         caixa de colisao do pe do corpo (bico, abertura, lado de dentro)
  pes proximos       distancia entre os pes / s
  juntas e torque    limites do corpo
  reconstrucao       altura da raiz normalizada pela altura em pe
  contagem de chute  kick_count_foot_box (desligado): o episodio conta como chute se a caixa do pe encostou na bola,
                     nao pela distancia do centro do pe; vale para o log e a trava do curriculo, nao para a recompensa
  andar              comando em m/s e rad/s, igual para todos; so a distancia que arma a troca chute -> andar
                     (k2n_kick_dist) acompanha a ponta do pe. Erro por corpo no log: verr_ (m/s) e yerr_ (rad/s)
  forca do chute     velocidade pedida em m/s, igual para todos; a partida em pe usa a altura do corpo. Por corpo no log:
                     ppay_ (chutes pagos / episodio), pok_ (pagos a ate 0,5 m/s do pedido), perr_ (pico - pedido, m/s),
                     pdok_ (pagos com a bola a ate 10 graus do alvo; >= 0,5 equivale a mediana <= 10)
  forca em niveis    kick_pow_p_set (desligado): p sorteado de uma lista fixa, e so em episodio que comeca chutando;
                     andar, e chutar depois de andar, seguem sem forca (gol, como no professor da troca)
  fim apos o chute   kick_pow_end_time (desligado): o lance que acaba depois do chute pago e corte de tempo (TIME, o
                     critico usa o valor do estado seguinte), nao fim com valor 0 (SUCC). Com SUCC chutar custa toda a
                     renda futura de estilo e de ficar junto a bola, e esperar ao lado dela compensa

reward_body_scale: false (versao "Sem normalizar recompensa", H1) devolve aos numeros da config, que sao os do corpo
de referencia, so a recompensa: distancia de contato, altura minima, distancia entre os pes e comprimentos do estilo.
Limites de junta e de torque continuam os do robo (o simulador os le do modelo); obs, reset, contagem de chute e
travas do curriculo nao mudam.

Com o corpo de referencia tudo volta aos valores da classe base (tests/unit/test_multi_soccer.py).
"""

import numpy as np
import torch

import envs.base_env as base_env
import envs.multi_body as multi_body
import envs.soccer.foot_touch as foot_touch
import envs.soccer.soccer_util as soccer_util
import envs.soccer.task_soccer_env as task_soccer_env

RECON_HEIGHT_DIM = 7            # [bola 4 | velocidade da base 3 | altura | ...], ver _compute_recon_tar
STAND_Z_MARK = -1000.0
POW_TOL = 0.5                   # m/s, a tolerancia da porta de forca
POW_DIR_TOL = 10.0              # graus, a tolerancia de direcao da mesma porta (so log)


class TaskSoccerMultiEnv(multi_body.MultiBodyMixin, task_soccer_env.TaskSoccerEnv):

    def __init__(self, env_config, engine_config, num_envs, device, visualize, record_video=False):
        self._init_bodies(env_config, num_envs, device)
        self._count_foot_box = bool(env_config.get("kick_count_foot_box", False))
        self._foot_touch = None
        # inclinacao lateral do tronco (para os dois lados) acima da folga; peso 0 = desligado
        self._reward_torso_side_w = float(env_config.get("reward_torso_side_w", 0.0))
        self._torso_side_max = float(env_config.get("torso_side_max", 0.05))
        # por corpo, desde o ultimo log: episodios, quedas, episodios com chute, gols, juntas no limite de
        # torque, passos
        self._mb_stats = torch.zeros([len(self._body_set["bodies"]), 6], device=device, dtype=torch.float)
        # por corpo, no modo andar: passos, soma do erro de velocidade, soma do erro de giro
        self._mb_nav = torch.zeros([len(self._body_set["bodies"]), 3], device=device, dtype=torch.float)
        self._kick_pow_end_time = bool(env_config.get("kick_pow_end_time", False))
        p_set = env_config.get("kick_pow_p_set", None)
        self._kick_pow_p_set = None if p_set is None else torch.tensor(p_set, device=device, dtype=torch.float)
        # por corpo, chute de forca: chutes pagos, dentro da tolerancia, soma do erro com sinal
        self._mb_pow = torch.zeros([len(self._body_set["bodies"]), 4], device=device, dtype=torch.float)
        super().__init__(env_config=env_config, engine_config=engine_config, num_envs=num_envs,
                         device=device, visualize=visualize, record_video=record_video)
        assert self._measurable_obs, "a descricao do corpo entra na obs mensuravel"
        # os cantos do pe dos termos de marcha sao do T1; na forca eles so alimentam diagnosticos de peso 0
        assert self._getup is None and not self._gait_terms_on, "getup e termos de marcha nao suportam varios corpos"
        assert self._cow_prob == 0.0 and self._cow2_stage == 0, "cow nao suporta varios corpos"
        return

    # ---------------------------------------------------------------- construcao

    def _build_env(self, env_id, config):
        body = self._body_set["bodies"][self._body_ids_np[env_id]]
        orig = self._init_root_pos
        self._init_root_pos = orig.clone()
        self._init_root_pos[2] = body["stand_height"]
        try:
            super()._build_env(env_id, dict(config, char_file=body["char_file"]))
        finally:
            self._init_root_pos = orig
        return

    def _build_sim_tensors(self, config):
        super()._build_sim_tensors(config)
        self._dof_limits_low, self._dof_limits_high = self._read_body_limits()
        self._torque_lim = self._mb_torque_lim.clamp_min(1e-3)
        self._set_body_kick_geometry()
        return

    def _set_body_kick_geometry(self):
        """Medidas do chute por env, a partir dos valores da config (que valem no corpo de referencia)."""
        bodies, ref = self._body_set["bodies"], self._ref_body
        toe = lambda b: b["foot_pos"][0] + b["foot_half"][0]
        self._mb_stand_z = self._mb_pick([b["stand_height"] for b in bodies])
        self._mb_stand_ratio = self._mb_stand_z / ref["stand_height"]
        self._ref_kick_contact = (self._kick_contact_dist, self._kick_contact_min_height)
        toe_extra = self._mb_pick([toe(b) - toe(ref) for b in bodies])
        self._kick_contact_dist = self._kick_contact_dist + toe_extra
        self._k2n_kick_dist = self._k2n_kick_dist + toe_extra
        self._kick_contact_min_height = self._kick_contact_min_height * self._mb_stand_ratio
        self._foot_out_sign = torch.tensor([1.0 if "left" in b else -1.0 for b in self._kick_feet_bodies],
                                           device=self._device)
        self._foot_box_c = self._mb_pick([b["foot_pos"] for b in bodies])
        self._foot_box_h = self._mb_pick([b["foot_half"] for b in bodies])
        return

    # --------------------------------------------------------------------- reset

    def _reset_char_placement(self, env_ids):
        # a classe base usa uma altura em pe unica: marca os envs que ela pos em pe e troca pela do corpo
        orig = self._stand_start_root_z
        self._stand_start_root_z = STAND_Z_MARK
        try:
            super()._reset_char_placement(env_ids)
        finally:
            self._stand_start_root_z = orig
        char_id = self._get_char_id()
        pos = self._engine.get_root_pos(char_id)[env_ids].clone()
        stand = pos[:, 2] < 0.5 * STAND_Z_MARK
        sid = env_ids[stand]
        if (len(sid) > 0):
            pos = pos[stand]
            pos[:, 2] = self._mb_stand_z[sid] + self._ground_z(sid)
            self._engine.set_root_pos(sid, char_id, pos)
        return

    def _kick_pow_bench_start(self, env_ids):
        # mesma marca de _reset_char_placement; a tarefa ja calculou os corpos com a altura marcada, entao refaz
        orig = self._stand_start_root_z
        self._stand_start_root_z = STAND_Z_MARK
        try:
            super()._kick_pow_bench_start(env_ids)
        finally:
            self._stand_start_root_z = orig
        char_id = self._get_char_id()
        pos = self._engine.get_root_pos(char_id)[env_ids]
        stand = pos[:, 2] < 0.5 * STAND_Z_MARK
        sid = env_ids[stand]
        if (len(sid) > 0):
            pos = pos[stand].clone()
            pos[:, 2] = self._mb_stand_z[sid] + self._ground_z(sid)
            self._engine.set_root_pos(sid, char_id, pos)
            self._reset_char_rigid_body_state(sid)
        return

    def _resample_kick_pow(self, env_ids, use):
        super()._resample_kick_pow(env_ids, use)
        if (self._kick_pow_p_set is not None and self._kick_pow_p_fixed < 0.0):
            p = self._kick_pow_p_set[torch.randint(len(self._kick_pow_p_set), [len(env_ids)], device=self._device)]
            self._kick_pow_p[env_ids] = torch.where(use, p, torch.zeros_like(p))
        return

    def _drop_kick_pow(self, env_ids):
        if (self._kick_pow_p_set is not None):
            self._kick_pow_on[env_ids] = False
            self._kick_pow_p[env_ids] = 0.0
            self._kick_tgt[env_ids] = self._goal_pos[env_ids]
            self._kick_tgt_on[env_ids] = False
        return

    def _reset_nav_mode(self, env_ids):
        super()._reset_nav_mode(env_ids)
        self._drop_kick_pow(env_ids[self._nav_mode[env_ids]])
        return

    def set_nav_mode(self, env_ids, nav):
        super().set_nav_mode(env_ids, nav)
        self._drop_kick_pow(env_ids)
        return

    def reset_to_spatial_benchmark(self, env_ids, ball_local_xy):
        # a classe base usa uma altura em pe unica: um grupo de envs por corpo, com a altura dele
        orig = self._stand_start_root_z
        body = self._env_body[env_ids]
        try:
            for i in torch.unique(body).tolist():
                sel = body == i
                self._stand_start_root_z = self._body_set["bodies"][i]["stand_height"]
                super().reset_to_spatial_benchmark(env_ids[sel], ball_local_xy[sel])
        finally:
            self._stand_start_root_z = orig
        return self._obs_buf, self._info

    # ----------------------------------------------------------------------- obs

    def get_mirror_task_key(self):
        return "TaskSoccerEnv"

    def _compute_recon_tar(self):
        tar = super()._compute_recon_tar()
        if (self._recon_paper_targets):
            z = self._engine.get_root_pos(self._get_char_id())[:, 2] - self._ground_z(None)
            tar[:, RECON_HEIGHT_DIM] = (z / self._mb_stand_ratio - 0.67) / 0.1
        return tar

    # ---------------------------------------------------------------- recompensa

    def _cache_task_reward(self, ball_pos, ball_vel, rolling):
        if (not self._kick_pow_enable):
            return self._cache_task_reward_scaled(ball_pos, ball_vel, rolling)
        paid = self._kick_pow_paid.clone()
        self._cache_task_reward_scaled(ball_pos, ball_vel, rolling)
        new = (self._kick_pow_paid & ~paid).float()
        v0 = soccer_util.kick_pow_target_speed(self._kick_pow_p, self._kick_pow_vmin, self._kick_pow_vmax)
        err = self._kick_pow_peak - v0
        self._mb_pow.index_add_(0, self._env_body, torch.stack(
            [new, new * (torch.abs(err) <= POW_TOL), new * err,
             new * (self._kick_pow_derr <= POW_DIR_TOL)], dim=-1))
        return

    def _cache_task_reward_scaled(self, ball_pos, ball_vel, rolling):
        if (self._reward_body_scale):
            return super()._cache_task_reward(ball_pos, ball_vel, rolling)
        own = (self._kick_contact_dist, self._kick_contact_min_height)
        self._kick_contact_dist, self._kick_contact_min_height = self._ref_kick_contact
        try:
            return super()._cache_task_reward(ball_pos, ball_vel, rolling)
        finally:
            self._kick_contact_dist, self._kick_contact_min_height = own

    def _cache_aux_reward(self, ball_pos):
        super()._cache_aux_reward(ball_pos)
        if (self._reward_torso_side_w != 0.0):
            root_rot = self._engine.get_root_rot(self._get_char_id())
            side_r = self._reward_torso_side_w * soccer_util.compute_torso_side_penalty(root_rot, self._torso_side_max)
            self._aux_reward_buf += side_r
            self._diag.add_mean("reward_torso_side", side_r)
        if (not self._reward_body_scale):
            return
        feet = self._engine.get_body_pos(self._get_char_id())[:, self._foot_body_ids]
        s = self._mb_scale.unsqueeze(-1)
        prox = lambda left, right: soccer_util.compute_foot_proximity_penalty(left, right, self._foot_min_dist)
        fix = self._reward_foot_proximity_w * (
            prox(feet[:, 0] / s, feet[:, 1] / s) - prox(feet[:, 0], feet[:, 1]))
        self._aux_reward_buf += fix
        self._diag.add_mean("reward_foot_proximity", fix)       # soma ao valor da classe base
        return

    def _cache_nav_reward(self):
        super()._cache_nav_reward()
        if (self._nav_vel_filter_s > 0.0):      # o erro que a recompensa ve: velocidade filtrada
            err = self._nav_cmd - self._nav_vel_filt
            row = torch.stack([torch.ones_like(err[:, 0]), torch.linalg.norm(err[:, 0:2], dim=-1), torch.abs(err[:, 2])], dim=-1)
            self._mb_nav.index_add_(0, self._env_body, row * self._nav_mode.unsqueeze(-1))
        return

    # ------------------------------------------------------------------ por corpo

    def _record_prev_states(self):
        super()._record_prev_states()
        if (self._count_foot_box):
            if (self._foot_touch is None):
                self._foot_touch = foot_touch.FootTouch(self)
            self._foot_touch.start()        # antes da fisica, depois de qualquer reposicionamento
        return

    def _update_done(self):
        if (not self._count_foot_box):
            return self._update_done_stats()
        # a classe base decide "chutou" por _ep_min_foot_dist < _kick_contact_dist: poe o valor do lado certo do
        # limite so durante a conta e devolve o original aos episodios que continuam
        self._foot_touch.step()
        dist = self._ep_min_foot_dist.clone()
        lim = torch.as_tensor(self._kick_contact_dist, device=dist.device)
        self._ep_min_foot_dist[:] = torch.where(self._foot_touch.touched(), torch.minimum(dist, lim - 1e-4),
                                                torch.maximum(dist, lim))
        self._update_done_stats()
        going = self._done_buf == base_env.DoneFlags.NULL.value
        self._ep_min_foot_dist[:] = torch.where(going, dist, self._ep_min_foot_dist)
        self._foot_touch.gap[~going] = 10.0
        return

    def _update_done_stats(self):
        # os contadores do episodio sao zerados pela classe base quando ele termina
        kicked = torch.logical_and(self._ep_min_foot_dist < self._kick_contact_dist, self._ep_peak_ball_speed > 1.0)
        super()._update_done()
        done = self._done_buf
        if (self._kick_pow_end_time):
            cut = (done == base_env.DoneFlags.SUCC.value) & self._kick_pow_active() & self._kick_pow_paid
            done[cut] = base_env.DoneFlags.TIME.value
            self._diag.add_sum("kick_pow_end_time", cut.float())
        ended = done != base_env.DoneFlags.NULL.value
        fell = (done == base_env.DoneFlags.FAIL.value) & ~self._ball_oob_buf
        sat = (torch.abs(self._engine.get_dof_forces(self._get_char_id())) >= 0.99 * self._torque_lim)
        row = torch.stack([ended.float(), fell.float(), (ended & kicked).float(), self._goal_scored_buf.float(),
                           sat.float().mean(dim=-1), torch.ones_like(self._time_buf)], dim=-1)
        self._mb_stats.index_add_(0, self._env_body, row)
        return

    def _sum_copies(self, table):
        """(corpos sem copias, linhas de table somadas entre as copias do mesmo corpo)."""
        bodies, idx = multi_body.unique_bodies(self._body_set["bodies"])
        rows = table.cpu().numpy().astype(np.float64)
        out = np.zeros([len(bodies), rows.shape[1]])
        np.add.at(out, idx, rows)
        return bodies, out

    def pop_body_stats(self):
        """{corpo: (episodios, quedas/episodio, chutes/episodio, gols/episodio, fracao das juntas no limite de
        torque)} desde a ultima chamada."""
        bodies, st = self._sum_copies(self._mb_stats)
        self._mb_stats.zero_()
        ep = np.maximum(st[:, 0], 1.0)
        return {b["name"]: (r[0], r[1] / e, r[2] / e, r[3] / e, r[4] / max(r[5], 1.0))
                for b, r, e in zip(bodies, st, ep)}

    def pop_nav_stats(self):
        """{corpo: (erro medio de velocidade, erro medio de giro)} no modo andar desde a ultima chamada; so corpos
        que andaram."""
        bodies, st = self._sum_copies(self._mb_nav)
        self._mb_nav.zero_()
        return {b["name"]: (r[1] / r[0], r[2] / r[0]) for b, r in zip(bodies, st) if r[0] > 0.0}

    def pop_pow_stats(self):
        """{corpo: (chutes pagos, fracao deles dentro da tolerancia, erro medio com sinal, fracao com direcao
        dentro da tolerancia)} desde a ultima chamada."""
        bodies, st = self._sum_copies(self._mb_pow)
        self._mb_pow.zero_()
        return {b["name"]: (r[0], r[1] / max(r[0], 1.0), r[2] / max(r[0], 1.0), r[3] / max(r[0], 1.0))
                for b, r in zip(bodies, st)}

    def record_diagnostics(self):
        diags = super().record_diagnostics()
        stats = self.pop_body_stats()
        keys = ("fall_", "kicked_", "goal_", "tsat_")
        generated = [b["name"] for b in self._body_set["bodies"] if b["params"] is not None]
        for name, row in stats.items():
            if (name not in generated):
                diags.update({k + name: v for k, v in zip(keys, row[1:])})
        if (generated):
            rows = np.array([stats[n][1:] for n in generated])
            diags.update({k + "gen": v for k, v in zip(keys, rows.mean(axis=0))})
            diags["fall_gen_worst"], diags["kicked_gen_worst"] = rows[:, 0].max(), rows[:, 1].min()
        if (self._kick_pow_enable):
            for name, (n, ok, err, dok) in self.pop_pow_stats().items():
                if (name not in generated):
                    diags["ppay_" + name] = n / max(stats[name][0], 1.0)
                    diags["pok_" + name], diags["perr_" + name], diags["pdok_" + name] = ok, err, dok
        if (self._nav_active()):
            nav = self.pop_nav_stats()      # as chaves saem sempre: o log tem colunas fixas
            zero = (0.0, 0.0)
            for name in stats:
                if (name not in generated):
                    diags["verr_" + name], diags["yerr_" + name] = nav.get(name, zero)
            if (generated):
                rows = np.array([nav.get(n, zero) for n in generated])
                diags["verr_gen"], diags["yerr_gen"] = rows.mean(axis=0)
                diags["verr_gen_worst"], diags["yerr_gen_worst"] = rows.max(axis=0)
        return diags
