"""Laco de distill_rt01.py movido para o pacote (doc 48 F4) sem mudar ordem de operacoes, RNG nem prints.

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
    # training env (DR, pushes, terrain, event switching) of the run, perception at full strength
    ov = {"percep_curriculum_start_samples": 0.0, "percep_curriculum_end_samples": 1.0,  # p = 1
          "percep_rt01": True, "percep_fov_deg": 360.0, "percep_rt01_scale": 1.0,
          "percep_rt01_scale_mix": [float(x) for x in a.scale_mix.split(",")],
          "curriculum_sample_offset": a.clock, "visualize_field": False, "visualize_debug_arrows": False}
    from utils import eval_boot  # noqa: E402
    ov.update(eval_boot.extra_env_overrides())
    env = env_builder.build_env(env_file=a.env_config, engine_file=a.engine_config, num_envs=a.num_envs,
                                device=dev, visualize=False, env_overrides=ov, record_video=False)


    def load_agent(cfg, ckpt, mode):
        ag = agent_builder.build_agent(cfg, env, dev)
        ag.load(ckpt); ag.set_mode(mode)
        return ag


    student = load_agent(a.agent_config, a.student, base_agent_module.AgentMode.TEST)
    teacher = load_agent(a.teacher_agent_config or a.agent_config, a.teacher, base_agent_module.AgentMode.TEST)
    teacher.eval()
    for p in teacher.parameters():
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


    t0 = time.time()
    for it in range(1, a.iters + 1):
        beta = a.beta + (a.beta_end - a.beta) * min(1.0, it / max(1, a.iters))
        O, L, R, W = [], [], [], []
        fell = 0
        with torch.no_grad():
            for _ in range(T):
                a_t, _ = teacher._decide_action(env.get_teacher_obs(), info)
                norm_obs = student._obs_norm.normalize(obs)
                mode = student._model.eval_actor(norm_obs).mode
                a_s = student._a_norm.unnormalize(mode + a.act_noise * torch.randn_like(mode))
                use_t = (torch.rand(n, device=dev) < beta)[:, None]
                O.append(obs.clone()); L.append(a_t); R.append(info["recon_tar"].clone())
                dxy = env._get_ball_pos()[:, 0:2] - env._engine.get_root_pos(env._get_char_id())[:, 0:2]
                W.append(1.0 + a.kick_w * (torch.linalg.norm(dxy, dim=-1) < a.kick_dist).float())
                obs, _, done, info = env.step(torch.where(use_t, a_t, a_s))
                fell += int((done == base_env.DoneFlags.FAIL.value).sum())
                done_ids = (done != base_env.DoneFlags.NULL.value).nonzero(as_tuple=False).flatten()
                if done_ids.numel() > 0:  # env.step does not reset: the rollout owner does (base_agent._reset_done_envs)
                    obs, info = env.reset(done_ids)
                if a.debug:
                    print("   dbg fail {} succ {} oob {} soft {} t_mean {:.2f} root_z {:.2f}".format(
                        int((done == base_env.DoneFlags.FAIL.value).sum()), int((done == base_env.DoneFlags.SUCC.value).sum()),
                        int(env._ball_oob_buf.sum()), int(env._soft_done_buf.sum()), float(env._time_buf.mean()),
                        float(env._engine.get_root_pos(env._get_char_id())[:, 2].mean())), flush=True)
        dg = env.record_diagnostics()
        print("   diag fall {:.3f} goal {:.3f} kick {:.3f}".format(
            dg.get("ep_fall_rate", -1), dg.get("ep_goal_rate", -1), dg.get("ep_kick_rate", -1)), flush=True)
        O = torch.cat(O); L = torch.cat(L); R = torch.cat(R); W = torch.cat(W)
        print("   kick-zone frac {:.3f}".format(float((W > 1.0).float().mean())), flush=True)
        y = student._a_norm.normalize(L)
        tot = {"act": 0.0, "recon": 0.0}; cnt = 0
        for _ in range(a.epochs):
            perm = torch.randperm(O.shape[0], device=dev)
            for s in range(0, O.shape[0], a.batch):
                b = perm[s:s + a.batch]
                no = student._obs_norm.normalize(O[b])
                pred = student._model.eval_actor(no).mode
                per = ((pred - y[b]) ** 2).mean(-1)
                loss = (per * W[b]).sum() / W[b].sum()
                if a.recon_w != 0.0:
                    rl = ((student._model.eval_recon(no) - R[b]) ** 2).mean()
                    loss = loss + a.recon_w * rl
                    tot["recon"] += float(rl)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                tot["act"] += float(per.mean())
                cnt += 1
        print("it {} beta {:.2f} fail+oob/step {:.4f} | act {:.4f} recon {:.4f} | {:.0f}s".format(
            it, beta, fell / (n * T), tot["act"] / cnt, tot["recon"] / cnt, time.time() - t0), flush=True)
        if it % a.save_every == 0 or it == a.iters:
            student.save(os.path.join(a.out_dir, "model_{:04d}.pt".format(it)))
            student.save(os.path.join(a.out_dir, "model.pt"))
            print("saved", it, flush=True)
    open(os.path.join(a.out_dir, "DONE"), "w").write("ok\n")
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
