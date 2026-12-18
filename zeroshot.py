"""Zero-shot test of the unadapted Qwen3-VL models on SLCD (paragraph "Zero-shot, the VLMs cannot read the script").

The 100 classes are the Saraiki words for the numbers 1-100, so the base model is asked which number
is written. 20 test images per class (2,000 in total) from the original writer-disjoint test split.
Results used in the paper: zeroshot.csv, zeroshot_Qwen3-VL-2B.csv, zeroshot_Qwen3-VL-4B.csv (this folder).

Usage (from the repository root):  python zeroshot/zeroshot.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from study_setup import load_study  # noqa: E402

nb_path = HERE.parent / "Saraiki_simulation" / "SLCD_LLM_Study.ipynb"
G = load_study(nb_path)
import json  # noqa: E402
nb = json.load(open(nb_path))
for cell in nb["cells"]:  # model paths and the VLM helper functions of the study notebook
    src = "".join(cell["source"])
    if cell["cell_type"] == "code" and ("ensure_hf_model" in src or "def load_vlm" in src):
        exec(compile(src, nb_path.name, "exec"), G)
torch, y_all, test_idx = G["torch"], G["y_all"], np.asarray(G["test_idx"])
load_vlm, to_vlm_image, vlm_generate = G["load_vlm"], G["to_vlm_image"], G["vlm_generate"]

rng = np.random.default_rng(7)
ZS_IDX = np.sort(np.concatenate([rng.choice(test_idx[y_all[test_idx] == c], 20, replace=False)
                                 for c in range(G["NUM_CLASSES"])]))
PROMPT = ("This image shows one handwritten word in Saraiki (Perso-Arabic script). The word is the name of a number "
          "between 1 and 100. Which number is it? Answer with the number in digits only.")
EASTERN = str.maketrans("\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
                        "01234567890123456789")


def parse(t):
    m = re.search(r"\d+", t.translate(EASTERN))
    return int(m.group()) if m else -1


rows = []
for name in ("Qwen3-VL-2B", "Qwen3-VL-4B"):
    model, proc = load_vlm(name)
    t0 = time.time()
    outs = vlm_generate(model, proc, [to_vlm_image(int(i)) for i in ZS_IDX], PROMPT, max_new_tokens=8)
    dt = (time.time() - t0) / len(ZS_IDX) * 1000
    pred, true = np.array([parse(o) for o in outs]), y_all[ZS_IDX] + 1
    k = int((pred == true).sum())
    ci = binomtest(k, len(ZS_IDX)).proportion_ci(method="wilson")
    rows.append(dict(model=name, n_eval=len(ZS_IDX), accuracy=k / len(ZS_IDX), ci_low=ci.low, ci_high=ci.high,
                     valid_number=float(((pred >= 1) & (pred <= 100)).mean()),
                     within_10=float((np.abs(pred - true) <= 10).mean()), infer_ms_per_image=dt))
    pd.DataFrame({"idx": ZS_IDX, "true": true, "pred": pred, "raw": outs}).to_csv(HERE / f"zeroshot_{name}.csv", index=False)
    del model, proc
    G["free_memory"]()
pd.DataFrame(rows).to_csv(HERE / "zeroshot.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
