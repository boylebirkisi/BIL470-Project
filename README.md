# Final report: reproduction

Every number, table and figure in `paper/main.pdf` is produced by the two scripts below. Nothing in
`paper/main.tex` is typed by hand: it reads `paper/numbers.tex`, `paper/tab_*.tex` and `paper/figs/*.pdf`.

## 1. Analysis (needs the private labels; CPU only)

On the machine that holds `multilabel.csv`, in the folder used for U5-U10. That folder needs:

- `features_ft/`, from U5, containing `emb_resnet18_ft.npy`, `stems.npy` and `resnet18_finetuned.pt`
- `train_clean.txt` and `val_clean.txt`, the visit-level split from U5
- no GPU: the script runs on the CPU in about 5 minutes

```
cp analysis/final_analysis.py <that folder>/
cd <that folder> && nix-shell "<path to>/HW7/shell.nix" --run "python -u final_analysis.py --out out 2>&1 | tee final.log"
```

Check the log for these three things:

- `val images with a visit seen in train: 0/712`
- `reproduction mismatches: none`, or a short list. Each mismatch is reported in the paper.
- `written: out/final_results.json and val_predictions.csv`

Copy `out/final_results.json` and `out/val_predictions.csv` back to `Final/analysis/`.

## 2. Numbers, figures and PDF (laptop)

```
cd Final
nix-shell shell.nix --run 'python build_numbers.py && cd paper && latexmk -pdf main.tex'
```

`build_numbers.py` also reads the weekly forms (`HW3`–`HW10` `part_b_form.json`) for the history figure and the
clustering numbers. It prints any of the 14 values in the U10 `all_methods` table that the refit does not
reproduce.

## Smoke test (no private data)

`final_analysis.py --quick` with a fake `multilabel.csv` checks that the whole pipeline runs. The PDF built from such
a run is stamped "SMOKE TEST", and its numbers mean nothing.

## 0. Upstream inputs (week 5, already done)

`analysis/week5/` holds the week-5 scripts that produced the inputs of step 1. They are copied from
`HW5/cluster/` and are not changed.

- `rebuild_split.py` builds the visit-level split (`train_clean.txt`, `val_clean.txt`) with seed 470.
- `finetune_extract.py` fine-tunes the ResNet18 and saves `features_ft/`. It needs the images and one GPU.
  Run it with `submit_finetune.sbatch` and the packages in `requirements.txt`.

Rerunning the fine-tuning on a GPU is not bit-exact, so step 1 starts from the saved `features_ft/` of week 5.
# BIL470-Project
# BIL470-Project
