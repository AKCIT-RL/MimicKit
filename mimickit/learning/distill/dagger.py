import os, time

import torch

import envs.base_env as base_env
from learning.distill.distiller import Distiller
from learning.distill.teacher_pool import KICK, NAV, DRIB


class DAggerDistiller(Distiller):
    """DAgger: rollout com mistura beta professor/aluno, rotulo do professor do modo, regressao do aluno
    (laco principal do distill_multi, movido sem mudar a ordem das operacoes)."""

    def start(self, kind):
        env, ids = self.env, self.ids
        env._nav_force = True if kind == "nav" else (False if kind == "drib" else None)
        env._drib_force = kind == "drib"
        env._reset_envs(ids); env._update_observations(ids); env._update_info(ids)
        return env._obs_buf, env._info, ~env._nav_mode

    def run(self):
        a, env, dev, student, opt, params = self.a, self.env, self.dev, self.student, self.opt, self.params
        sched, n, T = self.sched, self.n, self.T
        tp = self.teachers
        UPT, POW, pow_n = tp.UPT, tp.POW, tp.pow_n
        labels = tp.labels
        t0 = time.time()
        for it in range(1, a.iters + 1):
            if a.lr_warmup > 0:
                for g_ in opt.param_groups: g_["lr"] = a.lr * min(1.0, it / a.lr_warmup)
            kind = sched[(it - 1) % len(sched)]
            obs, info, pure = self.start(kind)  # every rollout starts fresh, so its kind holds for the whole rollout
            T = a.mix_horizon if (kind == "mix" and a.mix_horizon) else a.horizon
            beta = a.beta + (a.beta_end - a.beta) * min(1.0, it / max(1, a.iters))
            O, L, M, R, D, F_, DN = [], [], [], [], [], [], []
            fell = 0; miss = 0
            with torch.no_grad():
                for _ in range(T):
                    mode = torch.where(env._drib_mode, DRIB, torch.where(env._nav_mode, NAV, KICK))
                    pure = torch.logical_and(pure, mode != NAV)
                    a_t = labels(obs, info, mode, pure)
                    if getattr(student._model, "_mode_heads", False):
                        fr = student._obs_norm.normalize(obs)[:, :student._model._frame_dim]
                        miss += int((student._model.eval_mode(fr) != mode).sum())
                    mu = student._model.eval_actor(student._obs_norm.normalize(obs)).mode
                    a_s = student._a_norm.unnormalize(mu + a.act_noise * torch.randn_like(mu))
                    use_t = (torch.rand(n, device=dev) < beta)[:, None]
                    DN.append(env._getup.down.clone() if UPT is not None else torch.zeros(n, dtype=torch.bool, device=dev))
                    O.append(obs.clone()); L.append(a_t); M.append(mode); R.append(info["recon_tar"].clone())
                    obs, _, done, info = env.step(torch.where(use_t, a_t, a_s))
                    D.append(done != 0); F_.append(done == base_env.DoneFlags.FAIL.value)
                    fell += int((done == base_env.DoneFlags.FAIL.value).sum())
                    # env.step does not reset finished episodes (the agent does); without this a fallen robot keeps
                    # being labelled until the next rollout start, which matters once the horizon spans whole episodes
                    done_ids = (done != base_env.DoneFlags.NULL.value).nonzero(as_tuple=False).flatten()
                    if done_ids.numel() > 0:
                        obs, info = env.reset(done_ids)
                    pure = torch.where(done != 0, ~env._nav_mode, pure)
            dg = env.record_diagnostics()
            if POW:
                print("   pow labels/step {:.3f} per teacher {}".format(float(pow_n[-1]) / (n * T),
                      [round(float(x) / max(1.0, float(pow_n[-1])), 3) for x in pow_n[:-1]]), flush=True)
                pow_n.zero_()
            print("   diag {} route_miss {:.4f} fall {:.3f} nav_fall {:.3f} drib_fall {:.3f} goal {:.3f} kick {:.3f}".format(
                kind, miss / (n * T), dg.get("ep_fall_rate", -1), dg.get("nav_ep_fall_rate", -1), dg.get("drib_ep_fall_rate", -1),
                dg.get("ep_goal_rate", -1), dg.get("ep_kick_rate", -1)), flush=True)
            if UPT is not None:
                print("   up {}".format({k: round(float(v), 4) for k, v in dg.items() if k.startswith("up_")}), flush=True)
            Ot = torch.stack(O); Mt = torch.stack(M); Dt = torch.stack(D)  # [T, n, ...] for the smoothness term
            O = torch.cat(O); L = torch.cat(L); M = torch.cat(M); R = torch.cat(R); DN = torch.cat(DN)
            y = student._a_norm.normalize(L)
            w = torch.ones_like(M, dtype=torch.float)
            w[M == KICK] = a.kick_w; w[M == DRIB] = a.drib_w
            w[DN] = a.up_w
            if a.fail_mask_s > 0.0:
                K = int(round(a.fail_mask_s / env._engine.get_timestep()))
                big = torch.full((n,), 10 ** 6, device=dev, dtype=torch.long); nxt = big.clone(); fs = []
                for t_ in range(len(F_) - 1, -1, -1):  # steps until this episode's fall (big if it ends otherwise)
                    nxt = torch.where(F_[t_], torch.zeros_like(nxt), torch.where(D[t_], big, nxt + 1))
                    fs.append(nxt <= K)
                fs = torch.stack(fs[::-1]).reshape(-1)
                w[fs] = 0.0
                print("   fail_mask K {} masked {:.4f}".format(K, float(fs.float().mean())), flush=True)
            tot = torch.zeros(4, device=dev); cnt = torch.zeros(4, device=dev); M4 = torch.where(DN, 3, M); rec = 0.0; sm = 0.0; nb = 0
            for _ in range(a.epochs):
                perm = torch.randperm(O.shape[0], device=dev)
                for s in range(0, O.shape[0], a.batch):
                    b = perm[s:s + a.batch]
                    no = student._obs_norm.normalize(O[b])
                    per = ((student._model.eval_actor(no).mode - y[b]) ** 2).mean(-1)
                    loss = (w[b] * per).mean()
                    if a.recon_w != 0.0:
                        rl = ((student._model.eval_recon(no) - R[b]) ** 2).mean()
                        loss = loss + a.recon_w * rl
                        rec += float(rl)
                    # 2nd difference of the student mean action over 3 consecutive kick-mode steps of the same episode
                    t = int(torch.randint(0, T - 2, (1,)))
                    e_ = torch.randint(0, n, (a.smooth_envs,), device=dev)
                    ok = (Mt[t:t + 3, e_] == KICK).all(0) & ~Dt[t:t + 2, e_].any(0)
                    if bool(ok.any()):
                        mu3 = [student._model.eval_actor(student._obs_norm.normalize(Ot[t + k, e_[ok]])).mode for k in range(3)]
                        sl = ((mu3[2] - 2 * mu3[1] + mu3[0]) ** 2).mean()
                        sm += float(sl)
                        if a.smooth_w != 0.0:
                            loss = loss + a.smooth_w * sl
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                    tot.index_add_(0, M4[b], per.detach()); cnt.index_add_(0, M4[b], torch.ones_like(per))
                    nb += 1
            e = (tot / cnt.clamp(min=1)).tolist()
            frac = (cnt / cnt.sum()).tolist()
            print("it {} {} beta {:.2f} frac k/n/d/up {:.2f}/{:.2f}/{:.2f}/{:.2f} fail/step {:.4f} | act kick {:.4f} nav {:.4f} drib {:.4f} up {:.4f}"
                  " recon {:.4f} smooth {:.4f} | {:.0f}s".format(it, kind, beta, *frac, fell / (n * T), *e, rec / max(1, nb), sm / max(1, nb),
                                                   time.time() - t0), flush=True)
            if it % a.save_every == 0 or it == a.iters:
                student.save(os.path.join(a.out_dir, "model_{:04d}.pt".format(it)))
                student.save(os.path.join(a.out_dir, "model.pt"))
                print("saved", it, flush=True)
        self.finish()
