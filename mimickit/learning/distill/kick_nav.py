"""Laco de distill_kick_nav.py movido para o pacote (doc 48 F4) sem mudar ordem de operacoes, RNG nem prints.

O script em tools/lab/ so le os args e chama main(a)."""
import os, shutil, sys, time


def main(a):
    import torch
    import envs.base_env as base_env, envs.env_builder as env_builder
    import learning.agent_builder as agent_builder, learning.base_agent as base_agent_module
    import util.mp_util as mp_util, util.util as util

    dev = "cuda:0"
    mp_util.init(0, 1, dev, 6300 + (os.getpid() % 700))
    util.set_rand_seed(a.rand_seed)
    # training env (DR, pushes, terrain, event switching) with the curricula frozen at their final state
    ov = {"percep_curriculum_start_samples": 1.0e12, "percep_curriculum_end_samples": 2.0e12,
          "ball_curriculum_start_samples": 0.0, "ball_curriculum_end_samples": 0.0,
          "ball_behind_prob": 0.0, "ball_behind_start_samples": 0.0, "ball_behind_end_samples": 0.0,
          "steer_anneal_start_samples": 0.0, "steer_anneal_end_samples": 1.0, "curriculum_sample_offset": 1.0e9,
          "visualize_field": False, "visualize_debug_arrows": False,
          "nav_cmd_prob": a.nav_cmd_prob, "nav_switch_prob": a.nav_switch_prob}
    from utils import eval_boot  # noqa: E402
    ov.update(eval_boot.extra_env_overrides())
    env = env_builder.build_env(env_file=a.env_config, engine_file=a.engine_config, num_envs=a.num_envs,
                                device=dev, visualize=False, env_overrides=ov, record_video=False)


    def load_agent(cfg, ckpt, mode):
        ag = agent_builder.build_agent(cfg, env, dev)
        ag.load(ckpt); ag.set_mode(mode)
        return ag


    student = load_agent(a.agent_config, a.student, base_agent_module.AgentMode.TEST)
    nav_t = load_agent(a.nav_agent_config or a.agent_config, a.nav_teacher, base_agent_module.AgentMode.TEST)
    kick_t = load_agent(a.kick_agent_config or a.agent_config, a.kick_teacher, base_agent_module.AgentMode.TEST)
    for t in (nav_t, kick_t):
        t.eval()
        for p in t.parameters():
            p.requires_grad_(False)
    env.set_mode(base_env.EnvMode.TRAIN)  # DR / pushes / events on; the agents' own modes stay TEST (mode actions)
    student.eval()  # the obs normalizer must not drift: actions are the regression targets of fixed statistics
    params = student._model.get_actor_params()
    opt = torch.optim.Adam(params, lr=a.lr)
    os.makedirs(a.out_dir, exist_ok=True)
    for f in ("env_config", "agent_config"):
        shutil.copy(getattr(a, f), os.path.join(a.out_dir, f + ".yaml"))
    n, T = a.num_envs, a.horizon
    ids = torch.arange(n, device=dev)
    env._reset_envs(ids); env._update_observations(ids); env._update_info(ids)
    obs, info = env._obs_buf, env._info


    def teacher_actions(obs, info, nav, pure):
        a_nav, _ = nav_t._decide_action(obs, info)
        a_kick, _ = kick_t._decide_action(obs, info)
        # the kick specialist only labels episodes that never left kick mode (it falls 100% when it takes over from walking)
        use_kick = torch.logical_and(~nav, pure)
        return torch.where(use_kick[:, None], a_kick, a_nav)


    pure = ~env._nav_mode


    t0 = time.time()
    for it in range(1, a.iters + 1):
        beta = a.beta + (a.beta_end - a.beta) * min(1.0, it / max(1, a.iters))
        O, L, M, R = [], [], [], []
        fell = 0; n_nav = 0
        nav_only = a.nav_every > 0 and it % a.nav_every == 0
        if nav_only:
            env._nav_force = True
            env._reset_envs(ids); env._update_observations(ids); env._update_info(ids)
            obs, info = env._obs_buf, env._info
            pure = ~env._nav_mode
        with torch.no_grad():
            for _ in range(T):
                nav = env._nav_mode.clone()
                pure = torch.logical_and(pure, ~nav)
                a_t = teacher_actions(obs, info, nav, pure)
                norm_obs = student._obs_norm.normalize(obs)
                mode = student._model.eval_actor(norm_obs).mode
                a_s = student._a_norm.unnormalize(mode + a.act_noise * torch.randn_like(mode))
                use_t = (torch.rand(n, device=dev) < beta)[:, None]
                O.append(obs.clone()); L.append(a_t); M.append(nav); R.append(info["recon_tar"].clone())
                obs, _, done, info = env.step(torch.where(use_t, a_t, a_s))
                pure = torch.where(done != 0, ~env._nav_mode, pure)
                fell += int((done == base_env.DoneFlags.FAIL.value).sum())
                n_nav += int(nav.sum())
        if nav_only:
            env._nav_force = None
            env._reset_envs(ids); env._update_observations(ids); env._update_info(ids)
            obs, info = env._obs_buf, env._info
            pure = ~env._nav_mode
        dg = env.record_diagnostics()
        print("   diag fall {:.3f} nav_fall {:.3f} oob {:.3f} goal {:.3f} kick {:.3f}".format(
            dg.get("ep_fall_rate", -1), dg.get("nav_ep_fall_rate", -1), dg.get("ep_oob_rate", -1),
            dg.get("ep_goal_rate", -1), dg.get("ep_kick_rate", -1)), flush=True)
        O = torch.cat(O); L = torch.cat(L); M = torch.cat(M); R = torch.cat(R)
        y = student._a_norm.normalize(L)
        w = torch.where(M, 1.0, a.kick_w)
        tot = {"act_nav": 0.0, "act_kick": 0.0, "recon": 0.0}; cnt = 0
        for _ in range(a.epochs):
            perm = torch.randperm(O.shape[0], device=dev)
            for s in range(0, O.shape[0], a.batch):
                b = perm[s:s + a.batch]
                no = student._obs_norm.normalize(O[b])
                pred = student._model.eval_actor(no).mode
                per = ((pred - y[b]) ** 2).mean(-1)
                loss = (w[b] * per).mean()
                if a.recon_w != 0.0:
                    rl = ((student._model.eval_recon(no) - R[b]) ** 2).mean()
                    loss = loss + a.recon_w * rl
                    tot["recon"] += float(rl)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                m = M[b]
                tot["act_nav"] += float(per[m].mean()) if bool(m.any()) else 0.0
                tot["act_kick"] += float(per[~m].mean()) if bool((~m).any()) else 0.0
                cnt += 1
        print("it {} beta {:.2f} nav_frac {:.2f} fail+oob/step {:.4f} | act_nav {:.4f} act_kick {:.4f} recon {:.4f} | {:.0f}s".format(
            it, beta, n_nav / (n * T), fell / (n * T), tot["act_nav"] / cnt, tot["act_kick"] / cnt, tot["recon"] / cnt,
            time.time() - t0), flush=True)
        if it % a.save_every == 0 or it == a.iters:
            student.save(os.path.join(a.out_dir, "model_{:04d}.pt".format(it)))
            student.save(os.path.join(a.out_dir, "model.pt"))
            print("saved", it, flush=True)
    open(os.path.join(a.out_dir, "DONE"), "w").write("ok\n")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
