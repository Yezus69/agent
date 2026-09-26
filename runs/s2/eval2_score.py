import json, sys
sys.path.insert(0, "runs/s2")
from eval_score import arm, fisher_greater
A = {k: arm(f"runs/s2/eval2/{k}") for k in ("full_a", "full_b", "shuffled", "s2off")}
A["policy_v1"] = arm("runs/s2/eval/policy")
f = {k: A["full_a"][k] + A["full_b"][k] for k in ("episodes", "course", "plateau", "within300", "eps_pound", "pounds", "released", "stars", "deaths")}
out = {"arms": A, "full": f}
for other in ("policy_v1", "shuffled", "s2off"):
    o = A[other]
    for key in ("stars", "released", "eps_pound"):
        out[f"{key} full>{other} p"] = round(fisher_greater(f[key], f["episodes"], o[key], o["episodes"]), 6)
print(json.dumps(out, indent=1))
