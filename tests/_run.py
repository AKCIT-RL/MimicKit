import sys, importlib.util, traceback
spec = importlib.util.spec_from_file_location("t", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
bad = 0
for n in sorted(dir(m)):
    if n.startswith("test_"):
        try: getattr(m, n)(); print("PASS", n)
        except Exception: bad += 1; print("FAIL", n); traceback.print_exc()
print("TESTS_DONE bad=%d" % bad); sys.exit(1 if bad else 0)
