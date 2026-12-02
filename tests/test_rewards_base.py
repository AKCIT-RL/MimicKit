import importlib.util, os, sys
import torch

MK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MK, "mimickit", rel))
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


rb = _load("rb", "rewards/base.py")
tb = _load("tb", "envs/soccer/tasks/base.py")


class _Lin(rb.RewardTerm):
    def __init__(self, name, w, key):
        super().__init__(name, w); self.key = key

    def compute(self, state):
        return state[self.key]


class _T(tb.Task):
    def __init__(self, terms): self.terms = terms
    def obs_block(self): return None
    def reset(self, env_ids): return
    def done(self, *a, **k): return
    def diag(self, *a, **k): return
    def active_mask(self): return None


def _state(n=4096):
    g = torch.Generator().manual_seed(0)
    return {k: torch.randn(n, generator=g) * s for k, s in (("a", 1.0), ("b", 1e3), ("c", 1e-4), ("d", 7.0))}


def test_ordered_sum_bit_exact():
    s = _state()
    w = {"a": 0.37, "b": 1.1e-3, "c": 123.0, "d": 0.5}
    terms = [_Lin(k, w[k], k) for k in "abcd"]
    got = _T(terms).total(_T(terms).rewards(s))
    man = w["a"] * s["a"] + w["b"] * s["b"] + w["c"] * s["c"] + w["d"] * s["d"]
    assert torch.equal(got, man)
    # other order differs in float (the order matters, so the test is not vacuous)
    rev = _T(terms[::-1]); other = rev.total(rev.rewards(s))
    assert not torch.equal(got, other)


def test_zero_weight_contributes_zero():
    s = _state()
    terms = [_Lin("a", 0.37, "a"), _Lin("b", 0.0, "b"), _Lin("d", 0.5, "d")]
    t = _T(terms); parts = t.rewards(s)
    assert "b" not in parts
    assert torch.equal(t.total(parts), 0.37 * s["a"] + 0.5 * s["d"])
    assert torch.all(terms[1].weighted(s) == 0)  # weighted() of a zero-weight term is 0 as well


def test_gaussian_penalty_event():
    class G(rb.GaussianTerm):
        def error(self, st): return st["a"]
    class P(rb.PenaltyTerm):
        def value(self, st): return st["a"]
    class E(rb.EventTerm):
        def event(self, st): return st["a"] > 0
    s = _state()
    assert torch.equal(G("g", 1.0, 2.0).compute(s), torch.exp(-torch.square(s["a"] / 2.0)))
    assert torch.equal(P("p", 1.0, 0.5).compute(s), -torch.clamp(s["a"] - 0.5, min=0.0))
    assert torch.equal(E("e").compute(s), (s["a"] > 0).float())
