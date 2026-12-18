"""Near-duplicate check between test and training images (Section "The Copies in the Test Set").

For every test image, compute the highest pixel correlation with any training image of the same
class (and, separately, of any class). Images are the study's preprocessed 64x64 cache, flattened,
mean-centred and L2-normalised, so the correlation is 1 for identical images and is unaffected by
brightness and contrast.

Usage (from the repository root):
    python scripts/near_duplicate_check.py Saraiki_simulation/SLCD_LLM_Study.ipynb original
    python scripts/near_duplicate_check.py SLCD_dedup_simulation/SLCD_dedup_LLM_Study.ipynb dedup
    python scripts/near_duplicate_check.py HHLD_simulation/HHLD_LLM_Study.ipynb hhdd
Each call appends one row to results/near_duplicate_check.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study_setup import load_study  # noqa: E402

REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1]))
RESULTS = Path(os.environ.get("RESULTS_DIR", REPO / "results"))
nb, name = sys.argv[1], sys.argv[2]
G = load_study(REPO / nb)
X, y = G["X_all"], G["y_all"]
tr, te = np.asarray(G["train_idx"]), np.asarray(G["test_idx"])

Z = X.reshape(len(X), -1).astype(np.float32)
Z -= Z.mean(1, keepdims=True)
Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-6

same = np.full(len(te), -1.0, np.float32)
for c in np.unique(y[te]):
    a, b = te[y[te] == c], tr[y[tr] == c]
    if len(b):
        same[y[te] == c] = (Z[a] @ Z[b].T).max(1)
anyc = np.full(len(te), -1.0, np.float32)
for s in range(0, len(te), 512):
    anyc[s:s + 512] = (Z[te[s:s + 512]] @ Z[tr].T).max(1)

row = {"study": name, "n": len(X), "train": len(tr), "test": len(te),
       "same_ge0.99": round(float((same >= 0.99).mean()), 4),
       "same_ge0.95": round(float((same >= 0.95).mean()), 4),
       "same_ge0.9": round(float((same >= 0.90).mean()), 4),
       "any_ge0.95": round(float((anyc >= 0.95).mean()), 4),
       "median_same": round(float(np.median(same)), 3)}
out = RESULTS / "near_duplicate_check.csv"
out.parent.mkdir(exist_ok=True)
df = pd.read_csv(out) if out.exists() else pd.DataFrame()
df = pd.concat([df[df.get("study", pd.Series(dtype=str)) != name] if len(df) else df, pd.DataFrame([row])])
df.to_csv(out, index=False)
print(row)
