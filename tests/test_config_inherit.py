import glob, hashlib, importlib.util, json, os, tempfile
import yaml

MK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("config_util", os.path.join(MK, "mimickit", "util", "config_util.py"))
cu = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cu)


def _h(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()


def test_all_yamls_identical():
    files = []
    for sub in ("envs", "agents", "engines"):
        files += sorted(glob.glob(os.path.join(MK, "data", sub, "**", "*.yaml"), recursive=True))
    n = 0
    for f in files:
        raw = yaml.safe_load(open(f))
        if isinstance(raw, dict) and ("base" in raw or "set" in raw):
            continue  # arquivos novos com heranca: cobertos nos outros testes
        assert _h(cu.load_yaml_config(f)) == _h(raw), f
        n += 1
    print("YAMLs verificados:", n)
    assert n > 0


def test_kps1x_delta():
    d = os.path.join(MK, "data", "envs")
    a = cu.load_yaml_config(os.path.join(d, "mcwamp_t1_soccer_kps1x_delta_env.yaml"))
    b = yaml.safe_load(open(os.path.join(d, "mcwamp_t1_soccer_kps1x_env.yaml")))
    assert a == b and _h(a) == _h(b)
    print("kps1x delta == kps1x: hash", _h(a)[:12])


def test_chain_dotted_and_cycle():
    with tempfile.TemporaryDirectory() as t:
        w = lambda n, s: open(os.path.join(t, n), "w").write(s)
        w("a.yaml", "x: {y: 1, z: 2}\nl: [1, 2]\n")
        w("b.yaml", "base: a.yaml\nx: {z: 3}\nset: {x.w: 9}\n")
        w("c.yaml", "base: b.yaml\nset: {x.y: 7, l: [5]}\n")
        assert cu.load_yaml_config(os.path.join(t, "c.yaml")) == {"x": {"y": 7, "z": 3, "w": 9}, "l": [5]}
        w("p.yaml", "base: q.yaml\n"); w("q.yaml", "base: p.yaml\n")
        try:
            cu.load_yaml_config(os.path.join(t, "p.yaml"))
        except ValueError as e:
            assert "ciclo" in str(e)
        else:
            assert False, "ciclo nao detectado"


if __name__ == "__main__":
    test_all_yamls_identical(); test_kps1x_delta(); test_chain_dotted_and_cycle(); print("OK")
