"""Load a study notebook's data and writer-disjoint split without training anything.

Executes the notebook's code cells in order (setup, configuration, data loading) up to and
including the cell that defines `train_subset`, so every script uses exactly the split and the
nested training subsets of the study itself.

    G = load_study("SLCD_dedup_simulation/SLCD_dedup_LLM_Study.ipynb")
    G["X_all"], G["y_all"], G["train_idx"], G["test_idx"], G["train_subset"](10, 0)
"""
import json
import os
from pathlib import Path


def load_study(notebook_path):
    nb_path = Path(notebook_path).resolve()
    os.chdir(nb_path.parent)  # the notebooks use paths relative to their own folder
    nb = json.load(open(nb_path))
    G = {"__name__": "__main__"}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "ensure_hf_model" in src:  # model download cell: not needed here, and would download weights
            continue
        exec(compile(src, str(nb_path.name), "exec"), G)
        if "def train_subset" in src:
            return G
    raise RuntimeError("no cell defining train_subset found in " + str(nb_path))
