import json, os, sys
m = type(sys)("b"); m.PARTS = {os.path.basename(f)[:-3]: open(f).read() for f in sys.argv[1:]}
exec(open(os.path.dirname(os.path.abspath(__file__)) + "/brain.py").read(), m.__dict__)
said = []; m.print = lambda *a: said.append(" ".join(map(str, a)))
v = m.answers([(x, list(m.PARTS)) for x in (-3.0, -1.0, 0.0, 0.5, 3.0)])
print("\n".join(said) or f"runs: at -3, -1, 0, 0.5, 3 it says {[round(x, 3) for x in v]}"); sys.exit(bool(said))
