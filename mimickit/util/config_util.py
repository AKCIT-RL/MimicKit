import copy
import os

import yaml

_MK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_KEYS = ("base", "set")


def _read(file):
    with open(file, "r") as stream:
        return yaml.safe_load(stream)


def _is_inherit(cfg):
    return isinstance(cfg, dict) and any(k in cfg for k in _KEYS)


def has_inheritance(file):
    """True se o YAML usa `base:` ou `set:` (so entao o run grava o dict resolvido)."""
    return _is_inherit(_read(file))


def _resolve_base(base, file):
    cands = [os.path.join(os.path.dirname(os.path.abspath(file)), base),
             os.path.join(_MK_ROOT, base)]
    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError("base '{}' (de {}) nao encontrado em {}".format(base, file, cands))


def deep_merge(dst, src):
    """Retorna copia de dst com src aplicado; dicts mesclam, o resto substitui."""
    out = copy.deepcopy(dst)
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set_dotted(cfg, key, value):
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = copy.deepcopy(value)


def _resolve(file, stack):
    path = os.path.abspath(file)
    if path in stack:
        raise ValueError("ciclo de base: {}".format(" -> ".join(stack + [path])))
    raw = _read(path)
    if not _is_inherit(raw):
        return raw
    stack = stack + [path]
    own = {k: v for k, v in raw.items() if k not in _KEYS}
    base = raw.get("base")
    cfg = _resolve(_resolve_base(base, path), stack) if base else {}
    cfg = deep_merge(cfg if cfg is not None else {}, own)
    for k, v in (raw.get("set") or {}).items():
        _set_dotted(cfg, k, v)
    return cfg


def load_yaml_config(file):
    """yaml.safe_load, com heranca (`base:` + `set:`). Sem essas chaves devolve o objeto bruto."""
    return _resolve(file, [])
