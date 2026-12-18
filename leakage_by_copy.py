"""Accuracy on copied vs. unique test images in the original (non-deduplicated) split (Figure 2).

A test image counts as "copied" when a byte-identical file of the same class is in the training
subset of that run. Uses the file hashes in SLCD_duplicate_check/slcd_image_hashes_and_paper_split.csv
(one row per image of the original cache, in cache order) and the per-image predictions of seed 0.

Usage (from the repository root):
    python scripts/leakage_by_copy.py
Writes results/accuracy_by_leak_original_split.csv.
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
G = load_study(REPO / "Saraiki_simulation" / "SLCD_LLM_Study.ipynb")
y, test_idx, train_subset = G["y_all"], np.asarray(G["test_idx"]), G["train_subset"]
H = pd.read_csv(REPO / "SLCD_duplicate_check" / "slcd_image_hashes_and_paper_split.csv")
assert len(H) == len(y) and (H["y"].values == y).all(), "hash table does not match the image cache"
h = H["h"].values
pred_dir = REPO / "Saraiki_simulation" / "study_outputs" / "predictions"

rows = []
for model in ["CNN", "SigLIP 2", "Qwen3-VL-2B", "Qwen3-VL-4B"]:
    for n in [10, 50, 100, None]:
        stem = f"exp=learning_curve_model={model.replace(' ', '_')}_n={'all' if n is None else n}_seed=0"
        pf, xf = pred_dir / f"{stem}__pred.npy", pred_dir / f"{stem}__idx.npy"
        if not pf.exists():
            continue
        pred, idx = np.load(pf), np.load(xf)
        assert np.array_equal(idx, test_idx)
        tr = train_subset(n, 0)
        seen = set(zip(h[tr], y[tr]))
        copied = np.array([(h[i], y[i]) in seen for i in idx])
        ok = pred == y[idx]
        rows.append({"model": model, "n": "all" if n is None else n,
                     "pct_test_with_copy_in_train": round(100 * copied.mean(), 1),
                     "acc_on_copies": round(100 * ok[copied].mean(), 2),
                     "acc_on_unique": round(100 * ok[~copied].mean(), 2),
                     "acc_all": round(100 * ok.mean(), 2)})
out = RESULTS / "accuracy_by_leak_original_split.csv"
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).to_string(index=False))
