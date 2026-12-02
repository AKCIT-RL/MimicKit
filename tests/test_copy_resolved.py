import ast, importlib.util, os, shutil, tempfile, yaml

MK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("config_util", os.path.join(MK, "mimickit", "util", "config_util.py"))
cu = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cu)


def _load_copy_fn():
    # run.py importa torch (ausente no host): extrai so copy_file_to_dir do codigo real
    src = open(os.path.join(MK, "mimickit", "run.py")).read()
    node = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "copy_file_to_dir"][0]
    ns = {"os": os, "shutil": shutil, "yaml": yaml, "config_util": cu}
    exec(compile(ast.Module([node], []), "run.py", "exec"), ns)
    return ns["copy_file_to_dir"]


def test_copy_resolved():
    copy = _load_copy_fn()
    d = tempfile.mkdtemp()
    base = os.path.join(d, "base.yaml"); child = os.path.join(d, "child.yaml"); plain = os.path.join(d, "plain.yaml")
    open(base, "w").write("a: 1\nnest:\n  x: 2\n  y: 3\nlst: [1, 2]\n")
    open(child, "w").write("base: base.yaml\nset:\n  nest.y: 9\n  b: 7\n")
    open(plain, "w").write("# comentario\nz:   1\n")
    out = os.path.join(d, "out"); os.makedirs(out)
    copy(child, "env_config.yaml", out)
    resolved = cu.load_yaml_config(child)
    written = yaml.safe_load(open(os.path.join(out, "env_config.yaml")))
    assert written == resolved == {"a": 1, "nest": {"x": 2, "y": 9}, "lst": [1, 2], "b": 7}, written
    assert "base" not in written and "set" not in written
    assert cu.load_yaml_config(os.path.join(out, "env_config.yaml")) == resolved  # recarregar da o mesmo dict
    copy(plain, "p.yaml", out)  # sem base: copia byte a byte
    assert open(os.path.join(out, "p.yaml"), "rb").read() == open(plain, "rb").read()
    print("OK copy_file_to_dir")


if __name__ == "__main__":
    test_copy_resolved()
