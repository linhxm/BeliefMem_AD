import sys, runpy
sys.argv = ["p2_fusion.py"] + sys.argv[1:]
src = open(__file__.rsplit("p2_diag.py", 1)[0] + "p2_fusion.py", encoding="utf-8").read().split("# ---------------- tracker")[0]
g = {"__name__": "diag", "__file__": "p2_fusion.py"}; exec(compile(src, "p2_fusion.py", "exec"), g)
import numpy as np
for k in ("m", "a"):
    b, v = g["llr"][k]; s, d = g["hs"][f"{k}_s"], g["hs"][f"{k}_d"]
    print(f"--- {k}: bin_lo  same  diff  LLR")
    for i in range(len(v)):
        if s[i] + d[i] > 0:
            print(f"  {b[i]:8.3f} {int(s[i]):6d} {int(d[i]):6d} {v[i]:+.2f}")
