# Hidden Duplicates and Vision-Language Models: Lessons From a Saraiki Handwriting Dataset

Code for the article by M. A. Khan and K. Khan (submitted to *IEEE Intelligent Systems*).

The study compares a small CNN, a fine-tuned SigLIP 2 image encoder and Qwen3-VL-2B/4B (LoRA with a
classification head) on the Saraiki Language Character Dataset (SLCD), after finding that about 30% of
its files are byte-identical copies filed under different writer identities. It also trains classifiers
on the Qwen3-VL models' own frozen image encoders, and repeats the study on the Handwritten Hindko
Digits Dataset (HHDD).

## Files

| File | Purpose | Paper |
|---|---|---|
| `SLCD_LLM_Study.ipynb` | Original writer-disjoint study on all 49,993 SLCD images (with the duplicates) | Fig. 2, zero-shot test |
| `build_dedup.py` | Finds byte-identical copies and builds the deduplicated image set | Section "The Copies in the Test Set" |
| `SLCD_dedup_LLM_Study.ipynb` | Main study on the deduplicated SLCD (34,771 images) | Table 1, Fig. 3a |
| `encoder_ablation.py` | Classifiers on the frozen Qwen3-VL image encoders | Table 1, last two rows |
| `build_index.py`, `nn_within_class.py`, `groups.py` | Near-copy grouping of HHDD, used in place of writer IDs | |
| `HHLD_LLM_Study.ipynb` | The study repeated on HHDD | Fig. 3b |
| `study_setup.py` | Helper: loads a notebook's data and split without training | |
| `near_duplicate_check.py` | Nearest-training-image correlation of every test image | Section "The Copies in the Test Set" |
| `leakage_by_copy.py` | Accuracy on copied vs. unique test images (original split) | Fig. 2 |
| `zeroshot.py` | Zero-shot test of the unadapted Qwen3-VL models | Zero-shot paragraph |
| `make_figures.py` | Draws the paper's figures | Figs. 1-3 |

## Folder layout

The notebooks and scripts use relative paths. Arrange the files like this before running them:

```
Saraiki_simulation/SLCD_LLM_Study.ipynb
SLCD_dedup_simulation/SLCD_dedup_LLM_Study.ipynb
SLCD_dedup_simulation/encoder_ablation.py
SLCD_dedup_simulation/dedup/build_dedup.py
HHLD_simulation/HHLD_LLM_Study.ipynb
HHLD_simulation/dedup/build_index.py, nn_within_class.py, groups.py
scripts/study_setup.py, near_duplicate_check.py, leakage_by_copy.py
zeroshot/zeroshot.py
paper/make_figures.py
data/SLCD/   (SLCD images, one folder per class)
data/HHLD/   (HHDD images, folders 1 ... 100)
```

`SLCD_LLM_Study.ipynb` looks for the images in `Saraiki_simulation/data/SLCD`; create a link to
`data/SLCD` there or edit `DATA_DIR` in its configuration cell.

## Data and models

The images are not included. Download them from Mendeley Data:

* SLCD: https://doi.org/10.17632/tc9zv2wf2k.1
* HHDD: https://doi.org/10.17632/gz8r3spkns.3 (folder 30 is empty in version 3)

The models (`Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct`, `google/siglip2-base-patch16-224`)
are downloaded on first use into `../models`, next to the repository folder.

## Running

Python 3.9; all results were produced on a 16 GB Apple-silicon Mac (PyTorch MPS). `pip install -r requirements.txt`.

1. Run `Saraiki_simulation/SLCD_LLM_Study.ipynb` (builds the 64x64 image cache).
2. `cd SLCD_dedup_simulation && python dedup/build_dedup.py`
3. Run `SLCD_dedup_simulation/SLCD_dedup_LLM_Study.ipynb`, then `python encoder_ablation.py` in the same folder.
4. From the repository root: `python HHLD_simulation/dedup/build_index.py`, then `nn_within_class.py` and
   `groups.py`; then run `HHLD_simulation/HHLD_LLM_Study.ipynb`.
5. From the repository root:
   ```
   python scripts/near_duplicate_check.py Saraiki_simulation/SLCD_LLM_Study.ipynb original
   python scripts/near_duplicate_check.py SLCD_dedup_simulation/SLCD_dedup_LLM_Study.ipynb dedup
   python scripts/near_duplicate_check.py HHLD_simulation/HHLD_LLM_Study.ipynb hhdd
   python scripts/leakage_by_copy.py
   python zeroshot/zeroshot.py
   ```
6. `cd paper && python make_figures.py`

Steps 1, 3 and 4 take several days on a laptop, mostly for the Qwen3-VL runs. Finished runs are
skipped when a notebook is run again.

## Citation

Please cite the article and the dataset: M. A. Khan, K. Khan, A. Aloraini and R. U. Khan, "Saraiki
language characters dataset (SLCD)," *Data in Brief*, vol. 54, 110473, 2024.

## License

MIT (see `LICENSE`).
