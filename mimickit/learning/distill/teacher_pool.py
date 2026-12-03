import torch

KICK, NAV, DRIB = 0, 1, 2


class TeacherPool:
    """Professores de uma destilacao e a rotulagem por modo (corpo de labels()/pow_block() do distill_multi)."""

    def __init__(self, a, env, load_agent, dev):
        self.a = a
        self.env = env
        self.dev = dev
        self.T_ = {m: load_agent(getattr(a, f"{m}_agent_config") or a.agent_config, getattr(a, f"{m}_teacher"))
                   for m in ("kick", "nav", "drib")}
        if a.kick_b_teacher:
            self.T_["kick_b"] = load_agent(a.kick_b_agent_config or a.agent_config, a.kick_b_teacher)
        self.POW = []
        if a.pow_teachers:
            for spec in a.pow_teachers.split(","):
                f_ = spec.split(":")
                self.POW.append((float(f_[0]), float(f_[1]), float(f_[2]),
                                 load_agent(f_[4] if len(f_) > 4 else a.agent_config, f_[3])))
                print("pow teacher v0 [{}, {}) p_t {} <- {}".format(f_[0], f_[1], f_[2], f_[3]), flush=True)
            for _, _, _, t in self.POW:
                t.eval()
                for q in t.parameters():
                    q.requires_grad_(False)
        self.UPT = None
        if a.up_teacher:
            self.UPT = load_agent(a.up_agent_config or a.agent_config, a.up_teacher)
            self.UPT.eval()
            for q in self.UPT.parameters():
                q.requires_grad_(False)
        if a.switch_teacher:
            self.T_["switch"] = load_agent(a.switch_agent_config or a.agent_config, a.switch_teacher)
        for t in self.T_.values():
            t.eval()
            for p in t.parameters():
                p.requires_grad_(False)

    def setup(self, student, n):
        """Apos env.set_mode/student.eval: mascara do 2o professor de chute, dims do frame e contador de potencia."""
        a, env, dev = self.a, self.env, self.dev
        ids = torch.arange(n, device=dev)
        self.kick_b = ids < int(round(a.kick_b_frac * n)) if a.kick_b_teacher else None  # env -> second kick teacher
        self.FD = int(env.get_measurable_frame_dim()); self.SO = self.FD - 12  # steering block = frame dims [f-12, f-7)
        self.pow_n = torch.zeros(max(1, len(self.POW)) + 1, device=dev)
        if self.POW:  # the student must read the power block through its own (frozen) normalizer
            SO = self.SO
            print("student steer norm mean {} std {}".format([round(float(x), 3) for x in student._obs_norm._mean[SO:SO + 5]],
                  [round(float(x), 3) for x in student._obs_norm._std[SO:SO + 5]]), flush=True)
        return ids

    def pow_block(self, obs, p_t):
        """Frames carrying the power signature (steering slot 3 == -1, never produced by nav/drib/legacy kick) get the
        block a teacher was trained on: [0, 0, p_t, -1, p_t], or zeros for a legacy teacher (p_t < 0).
        p_t nan (spec 'v_lo:v_hi:nan:ckpt'): continuous-power teacher (exp power/kps), sees the student's own block."""
        FD, SO = self.FD, self.SO
        if p_t != p_t:
            return obs
        o = obs.clone(); v = o.view(o.shape[0], -1, FD)
        sig = v[..., SO + 3] < -0.5
        blk = torch.zeros(5, device=o.device) if p_t < 0 else torch.tensor([0.0, 0.0, p_t, -1.0, p_t], device=o.device)
        v[..., SO:SO + 5] = torch.where(sig[..., None], blk, v[..., SO:SO + 5])
        return o

    def labels(self, obs, info, mode, pure):
        a, env, T_, POW, UPT, kick_b, pow_n = self.a, self.env, self.T_, self.POW, self.UPT, self.kick_b, self.pow_n
        FD, SO, pow_block = self.FD, self.SO, self.pow_block
        obs_l = pow_block(obs, -1.0) if POW else obs  # the legacy teachers never saw the power block
        acts = {m: t._decide_action(obs_l, info)[0] for m, t in T_.items()}
        if kick_b is not None:
            acts["kick"] = torch.where(kick_b[:, None], acts.pop("kick_b"), acts["kick"])
        if a.switch_teacher:  # pure kick -> kick teacher, kick after a nav->kick switch -> switch teacher
            out = torch.where(pure[:, None], acts["kick"], acts["switch"])
            out = torch.where((mode == NAV)[:, None], acts["nav"], out)
        else:
            use_kick = (mode == KICK) if a.switch_label == "kick" else torch.logical_and(mode == KICK, pure)
            out = torch.where(use_kick[:, None], acts["kick"], acts["nav"])
        out = torch.where((mode == DRIB)[:, None], acts["drib"], out)
        if POW:
            v0 = env._kick_pow_vmin + env._kick_pow_p * (env._kick_pow_vmax - env._kick_pow_vmin)
            pw = env._kick_pow_on & (mode == KICK) & pure
            pow_n[-1] += float(pw.sum())
            for j, (lo, hi, p_t, t) in enumerate(POW):
                sel = pw & (v0 >= lo) & (v0 < hi)
                if bool(sel.any()):
                    out = torch.where(sel[:, None], t._decide_action(pow_block(obs, p_t), info)[0], out)
                    pow_n[j] += float(sel.sum())
        if UPT is not None:  # the get-up teacher never saw a steering block: zero it
            o = obs.clone(); o.view(o.shape[0], -1, FD)[..., SO:SO + 5] = 0.0
            out = torch.where(env._getup.down[:, None], UPT._decide_action(o, info)[0], out)
        return out
