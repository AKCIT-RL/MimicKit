import os, shutil, sys

import torch, yaml

import envs.base_env as base_env, envs.env_builder as env_builder
import learning.agent_builder as agent_builder, learning.base_agent as base_agent_module
import util.mp_util as mp_util, util.util as util
from learning.distill.teacher_pool import TeacherPool


class Distiller:
    """Base da destilacao: monta env, aluno, professores e otimizador (setup do distill_multi, mesma ordem)."""

    # curricula frozen at their final state, as in distill_kick_nav.py
    def env_overrides(self):
        a = self.a
        nav_cfg = yaml.safe_load(open(a.nav_env)); kick_cfg = yaml.safe_load(open(a.kick_env))
        ov = {"percep_curriculum_start_samples": 1.0e12, "percep_curriculum_end_samples": 2.0e12,
              "ball_curriculum_start_samples": 0.0, "ball_curriculum_end_samples": 0.0,
              "ball_behind_prob": 0.0, "ball_behind_start_samples": 0.0, "ball_behind_end_samples": 0.0,
              "steer_anneal_start_samples": 0.0, "steer_anneal_end_samples": 1.0, "curriculum_sample_offset": 1.0e9,
              "visualize_field": False, "visualize_debug_arrows": False,
              "nav_cmd_prob": a.nav_cmd_prob, "nav_switch_prob": a.nav_switch_prob}
        ov.update({k: v for k, v in nav_cfg.items() if k.startswith("nav_") and k not in ov})
        if a.nav_axis_all:
            ov["nav_axis_all"] = True
        ov.update({k: v for k, v in kick_cfg.items() if k.startswith(("k2n_", "kick_to_nav"))})
        if a.pow_teachers:
            pow_cfg = yaml.safe_load(open(a.pow_env))
            ov.update({k: v for k, v in pow_cfg.items() if k.startswith(("kick_tgt", "kick_pow"))})
            # p ~ U(0, 1) on a kick_tgt_prob share of the kick episodes; the target angle at its final value (the DAgger clock
            # offset 1e9 is below the teachers' kick_tgt_ang schedule)
            ov.update({"kick_pow_enable": True, "kick_tgt_prob": a.pow_prob, "kick_pow_adapt": False, "kick_pow_p_lo": 0.0,
                       "kick_pow_p_lo_start_samples": -1, "kick_pow_p_fixed": -1.0, "kick_pow_p_slot4": True,
                       "kick_tgt_ang_start_samples": -1})
        if a.action_filter_alpha is not None:  # exp power/kps: the deploy runs without filter (alpha 1.0)
            ov["action_filter_alpha"] = a.action_filter_alpha
        if a.up_teacher:
            up_cfg = yaml.safe_load(open(a.up_env))
            gcfg = dict(up_cfg["getup"]); gcfg.update({"prob": a.up_prob, "route": True, "fall_continue": True})
            ov.update({"getup_enable": True, "getup": gcfg, "action_filter_down_alpha": a.up_filter})
        from utils import eval_boot  # noqa: E402
        ov.update(eval_boot.extra_env_overrides())
        print("env overrides:", {k: ov[k] for k in sorted(ov) if k.startswith(("nav_", "k2n_", "kick_to_nav"))}, flush=True)
        return ov

    def load_agent(self, cfg, ckpt):
        ag = agent_builder.build_agent(cfg, self.env, self.dev)
        ag.load(ckpt); ag.set_mode(base_agent_module.AgentMode.TEST)
        return ag

    def load_student(self):
        a, env, dev = self.a, self.env, self.dev
        if a.student_agent_config:
            # capacity test: another actor size; normalizers, encoder and every same-shape tensor come from --student
            student = agent_builder.build_agent(a.student_agent_config, env, dev)
            src, own = torch.load(a.student, map_location=dev), student.state_dict()
            keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
            if a.deepen:
                # function-preserving: relu(I @ relu(h)) == relu(h), so the deeper actor starts as the 2-layer --student
                p = "_model._actor_layers."
                keep.pop(p + "2.weight", None); keep.pop(p + "2.bias", None)
                keep[p + "2.weight"] = torch.eye(own[p + "2.weight"].shape[0], device=dev)
                keep[p + "2.bias"] = torch.zeros_like(own[p + "2.bias"])
                keep[p + "4.weight"], keep[p + "4.bias"] = src[p + "2.weight"], src[p + "2.bias"]
            # mode_heads (doc 35, 87): the nav and drib heads start as copies of the actor, so the student starts as --student
            for i in range(2):
                for hp, ap_ in (("_model._head_layers.{}.".format(i), "_model._actor_layers."),
                                ("_model._head_means.{}.".format(i), "_model._action_dist._mean_net.")):
                    for k in own:
                        if k.startswith(hp) and k not in keep:
                            keep[k] = keep[ap_ + k[len(hp):]].clone()
            student.load_state_dict({**own, **keep})  # the agent override takes no strict=
            print("student: {} tensors from {}, fresh: {}".format(len(keep), a.student, sorted(set(own) - set(keep))), flush=True)
            if getattr(student._model, "_mode_heads", False):
                student._model.set_mode_obs_norm(student._obs_norm._mean, student._obs_norm._std)
            student.set_mode(base_agent_module.AgentMode.TEST)
        else:
            student = self.load_agent(a.agent_config, a.student)
        return student

    def __init__(self, a):
        self.a = a
        self.dev = dev = "cuda:0"
        mp_util.init(0, 1, dev, 6300 + (os.getpid() % 700))
        util.set_rand_seed(a.rand_seed)
        self.sched = a.schedule.split(",")
        assert set(self.sched) <= {"mix", "mixl", "nav", "drib"}, self.sched  # mixl = mix with --horizon (reaches nav->kick switches)
        ov = self.env_overrides()
        self.env = env_builder.build_env(env_file=a.drib_env, engine_file=a.engine_config, num_envs=a.num_envs,
                                         device=dev, visualize=False, env_overrides=ov, record_video=False)
        self.student = self.load_student()
        self.teachers = TeacherPool(a, self.env, self.load_agent, dev)
        self.env.set_mode(base_env.EnvMode.TRAIN)
        self.student.eval()  # fixed obs normalizer: the targets are regressed in fixed statistics
        student = self.student
        params = student._model.get_actor_params()
        if a.freeze_enc:
            m_ = student._model
            frozen = {id(q) for mod in (m_._enc_layers, m_._enc_out, m_._dec_layers, m_._dec_out) for q in mod.parameters()}
            params = [q for q in params if id(q) not in frozen]
        self.params = params
        self.opt = torch.optim.Adam(params, lr=a.lr)
        os.makedirs(a.out_dir, exist_ok=True)
        shutil.copy(a.kick_env, os.path.join(a.out_dir, "env_config.yaml"))
        shutil.copy(a.nav_env, os.path.join(a.out_dir, "env_nav.yaml"))
        shutil.copy(a.drib_env, os.path.join(a.out_dir, "env_drib.yaml"))
        shutil.copy(a.student_agent_config or a.agent_config, os.path.join(a.out_dir, "agent_config.yaml"))
        self.n, self.T = a.num_envs, a.horizon
        self.ids = self.teachers.setup(student, self.n)

    def run(self):
        raise NotImplementedError

    def finish(self):
        open(os.path.join(self.a.out_dir, "DONE"), "w").write("ok\n")
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
