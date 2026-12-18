# Builds the deduplicated SLCD cache used by SLCD_dedup_LLM_Study.ipynb (run from SLCD_dedup_simulation/)
import numpy as np, pandas as pd, hashlib, re
B = "../"
s = np.load(B + "Saraiki_simulation/study_cache/slcd_64px_inkcrop_v1.npz", allow_pickle=True)
X, y, P = s["X"], s["y"], s["paths"]
md5 = np.array([hashlib.md5(open(B + p, "rb").read()).hexdigest() for p in P])
g = pd.DataFrame({"path": P, "y": y, "md5": md5, "writer": [re.search(r"S-(\d+)", p).group(1) for p in P]})
g["n_copies"] = g.groupby("md5").md5.transform("size"); g["n_classes"] = g.groupby("md5").y.transform("nunique")
g["r"] = np.random.default_rng(42).random(len(g))
keep = g[g.n_classes == 1].sort_values("r").drop_duplicates("md5").index.sort_values()
g["kept"] = False; g.loc[keep, "kept"] = True
g.drop(columns="r").to_csv("dedup/slcd_dedup_index.csv", index=False)
np.savez_compressed("study_cache/slcd_dedup_64px_inkcrop_v1.npz", X=X[keep], y=y[keep], paths=P[keep])
print(len(g), "->", len(keep))
