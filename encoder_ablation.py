"""Encoder-only ablation for the deduplicated SLCD study.

Question: how much does the Qwen3-VL language model (adapted with LoRA) add on top of
the model's own image encoder?  In the LoRA runs the image encoder is frozen and LoRA
touches only the language model, so the matching ablation is a classifier on the
*frozen* Qwen3-VL image-encoder output (the merged visual tokens the language model
receives), trained on the same nested subsets, seeds and test writers.

Two heads per encoder: linear probe and a small MLP, both on mean+max pooled tokens.
Features are computed once (no augmentation); heads are selected on the full
validation set.  Nothing in the existing study is modified: all outputs go to
study_outputs/encoder_ablation/.

Run from SLCD_dedup_simulation/:  python3 encoder_ablation.py
"""
import json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
nb = json.load(open(HERE / "SLCD_dedup_LLM_Study.ipynb"))
src = lambda i: "".join(nb["cells"][i]["source"])

# Reuse the study's own setup, data, split and bookkeeping code (cells 2-16).
G = {"__name__": "__main__"}
for i in (2, 4, 6, 8, 10, 12, 14, 16):
    exec(compile(src(i), f"cell{i}", "exec"), G)

np, torch, nn, F, pd = G["np"], G["torch"], G["nn"], G["F"], G["pd"]
DEVICE, X_all, y_all = G["DEVICE"], G["X_all"], G["y_all"]
train_idx, val_idx, test_idx = G["train_idx"], G["val_idx"], G["test_idx"]
NUM_CLASSES, train_subset, set_seed = G["NUM_CLASSES"], G["train_subset"], G["set_seed"]
from PIL import Image

OUT = G["OUT_DIR"] / "encoder_ablation"
(OUT / "features").mkdir(parents=True, exist_ok=True)
(OUT / "predictions").mkdir(parents=True, exist_ok=True)
G["RESULTS_CSV"] = OUT / "runs.csv"          # record() writes here, not to all_runs.csv
G["PRED_DIR"] = OUT / "predictions"
record, run_key, done = G["record"], G["run_key"], G["done"]

CHECK = "--check" in sys.argv
PLAN = {10: [0, 1, 2], 50: [0, 1, 2], 100: [0, 1, 2], None: [0, 1, 2]}
VLM_IMG, VLM_SIZE, VLM_DTYPE = G["VLM_IMG"], G["VLM_SIZE"], G["VLM_DTYPE"]


def image(i):
    # identical to to_vlm_image(i, augment=False): dark ink on white, 192 x 192 RGB
    return Image.fromarray(255 - X_all[i]).resize((VLM_IMG, VLM_IMG), Image.BICUBIC).convert("RGB")


@torch.no_grad()
def extract(name, batch=32):
    f = OUT / "features" / f"{name}.npy"
    if f.exists():
        meta = json.load(open(f.with_suffix(".json")))
        return np.load(f), meta
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    path = G["VLM_PATHS"][name]
    proc = AutoProcessor.from_pretrained(path)
    full = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=VLM_DTYPE, attn_implementation="eager")
    vis = full.model.visual.to(DEVICE).eval()
    n_vis = sum(p.numel() for p in vis.parameters()) / 1e6
    del full
    G["free_memory"]()
    feats, t0 = [], time.time()
    N = 64 if CHECK else len(X_all)
    for s in range(0, N, batch):
        idx = range(s, min(s + batch, len(X_all)))
        enc = proc.image_processor(images=[image(i) for i in idx], return_tensors="pt", size=VLM_SIZE)
        pv = enc["pixel_values"].to(DEVICE, VLM_DTYPE)
        thw = enc["image_grid_thw"].to(DEVICE)
        out = vis(pv, grid_thw=thw)
        if isinstance(out, (tuple, list)):
            tok = out[0]
        elif getattr(out, "pooler_output", None) is not None:
            tok = out.pooler_output
        else:
            tok = out.last_hidden_state
        counts = (thw.prod(-1) // (vis.spatial_merge_size ** 2)).tolist()
        for t in torch.split(tok.float(), counts):
            feats.append(torch.cat([t.mean(0), t.amax(0)]).cpu())
        if s // batch % 50 == 0:
            print(f"  [{name} encoder] {s + len(idx):,}/{len(X_all):,} images ({(time.time() - t0) / 60:.1f} min)", flush=True)
    secs = time.time() - t0
    Fm = torch.stack(feats).numpy().astype(np.float32)
    if CHECK:
        print(f"CHECK OK: {name} features {Fm.shape}, {1000 * secs / N:.1f} ms/image, encoder {n_vis:.0f}M params", flush=True)
        sys.exit(0)
    meta = {"encoder_params_M": n_vis, "ms_per_image": 1000 * secs / len(X_all), "dim": int(Fm.shape[1])}
    np.save(f, Fm)
    json.dump(meta, open(f.with_suffix(".json"), "w"))
    del vis
    G["free_memory"]()
    return Fm, meta


def train_head(Fm, tr, kind, seed, steps=1500, eval_every=50):
    set_seed(seed)
    mu, sd = Fm[tr].mean(0), Fm[tr].std(0) + 1e-6
    Z = torch.from_numpy((Fm - mu) / sd)
    d = Z.shape[1]
    if kind == "linear":
        head = nn.Linear(d, NUM_CLASSES)
    else:
        head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 1024), nn.GELU(), nn.Dropout(0.3), nn.Linear(1024, NUM_CLASSES))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr, ytr = Z[tr], torch.from_numpy(y_all[tr]).long()
    Xva, yva = Z[val_idx], y_all[val_idx]
    bs = min(256, len(tr))
    best, state, t0 = -1, None, time.time()
    g = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        head.train()
        b = torch.randint(0, len(tr), (bs,), generator=g)
        loss = loss_fn(head(Xtr[b]), ytr[b])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % eval_every == 0 or step == steps:
            head.eval()
            with torch.no_grad():
                acc = (head(Xva).argmax(1).numpy() == yva).mean()
            if acc > best:
                best, state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    t1 = time.time()
    with torch.no_grad():
        pred = head(Z[test_idx]).argmax(1).numpy()
    n_head = sum(p.numel() for p in head.parameters()) / 1e6
    return pred, time.time() - t0, time.time() - t1, n_head, best


for name in ("Qwen3-VL-2B", "Qwen3-VL-4B"):
    print(f"== {name}: frozen image encoder features", flush=True)
    Fm, meta = extract(name)
    print(f"   {meta}", flush=True)
    for kind in ("linear", "mlp"):
        model = f"{name} encoder + {kind} head"
        for n_pc, seeds in PLAN.items():
            for seed in seeds:
                key = run_key(exp="encoder_ablation", model=model, n=n_pc, seed=seed)
                if done(key):
                    continue
                tr = train_subset(n_pc, seed)
                pred, train_s, head_s, n_head, best_val = train_head(Fm, tr, kind, seed)
                infer_s = meta["ms_per_image"] / 1000 * len(test_idx) + head_s
                record(key, "encoder_ablation", model, n_pc, seed, test_idx, pred, train_s, infer_s,
                       meta["encoder_params_M"] + n_head, n_head,
                       notes=f"frozen encoder (merged visual tokens, mean+max pooled), no augmentation; "
                             f"train_minutes excludes the one-off feature extraction "
                             f"({meta['ms_per_image']:.1f} ms/image); best val {best_val:.4f}")
print("ENCODER ABLATION DONE", flush=True)
