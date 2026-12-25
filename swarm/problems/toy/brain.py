"""The brain of the rehearsal: the sum of its parts."""
PARTS = globals().get("PARTS", {})
KEY = globals().get("KEY", "")


class Base:
    """from brain import Base; class Part(Base): def term(self, x): return a number that is added to the answer"""

    NEEDS = ()

    def __init__(self, brain):
        self.brain = brain

    def term(self, x):
        return 0.0


def answers(asked):
    """asked: [(x, [parts that are on])] -> what the brain says"""
    import sys
    import traceback
    from types import ModuleType

    b = ModuleType("brain")
    b.Base = Base
    sys.modules["brain"] = b
    made, out = {}, []
    for n, code in PARTS.items():
        try:
            m = ModuleType(n)
            exec(compile(code, n + ".py", "exec"), m.__dict__)
            made[n] = m.Part(made)
        except Exception:
            print(f"{KEY}PART {n} BROKE while waking up: " + traceback.format_exc(limit=-1).replace("\n", " | "))
    for x, on in asked:
        s = 0.0
        for n in on:
            if n in made:
                try:
                    s += float(made[n].term(x))
                except Exception:
                    print(f"{KEY}PART {n} BROKE while term: " + traceback.format_exc(limit=-1).replace("\n", " | "))
                    made.pop(n)
        out.append(s)
    return out
