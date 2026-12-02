"""Imprime as chaves efetivas que diferem entre dois configs YAML (herdam via base/set).
Uso: python3 tools/exp_diff.py A.yaml B.yaml"""
import importlib.util
import os
import sys

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mimickit", "util", "config_util.py")
_spec = importlib.util.spec_from_file_location("config_util", _p)
config_util = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config_util)

_MISSING = "<ausente>"


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = "{}.{}".format(prefix, k) if prefix else str(k)
            if isinstance(v, dict) and v:
                out.update(flatten(v, key))
            else:
                out[key] = v
    else:
        out[prefix or "<raiz>"] = d
    return out


def diff(a, b):
    fa, fb = flatten(a), flatten(b)
    res = []
    for k in sorted(set(fa) | set(fb)):
        va, vb = fa.get(k, _MISSING), fb.get(k, _MISSING)
        if va != vb:
            res.append((k, va, vb))
    return res


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    a, b = (config_util.load_yaml_config(f) for f in argv[1:])
    d = diff(a, b)
    for k, va, vb in d:
        print("{}: {!r} -> {!r}".format(k, va, vb))
    print("# {} chave(s) diferente(s)".format(len(d)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
