# =====================================================================================
# U5 Part B - step 0: rebuild a group-clean (visit-level) train/val split
#   python rebuild_split.py --data-dir . --out .
# Run with multilabel.csv, train.txt, val.txt (the provider's files) next to this script.
#
# Why: the provider's split is probably not patient-level -- 48% of its val images share a
# filename prefix (visit) with a train image. All downstream hyperparameter choices in this
# pipeline already use StratifiedGroupKFold grouped by prefix on TRAIN, but that does nothing
# about leakage across the TRAIN/VAL boundary itself. This script fixes that boundary: it pools
# train+val, regroups by prefix with StratifiedGroupKFold, and writes a new split with zero
# shared prefixes by construction.
# Outputs (in --out): train_clean.txt, val_clean.txt (same line format as the originals).
# =====================================================================================
import argparse, os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 470


def read_lines(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description="Rebuild a group-clean (visit-level) train/val split")
    ap.add_argument("--data-dir", default=".", help="folder with multilabel.csv, train.txt, val.txt")
    ap.add_argument("--out", default=".", help="where to write train_clean.txt / val_clean.txt")
    ap.add_argument("--n-splits", type=int, default=19,
                     help="StratifiedGroupKFold folds; new val size ~= pool_size / n_splits")
    args = ap.parse_args()

    labels = pd.read_csv(os.path.join(args.data_dir, "multilabel.csv"))
    labels["stem"] = labels["fileName"].map(lambda f: Path(f).stem)
    label_of = dict(zip(labels["stem"], labels["advanced"]))
    CLASS_NAMES = sorted(labels["advanced"].unique())
    cls = {c: i for i, c in enumerate(CLASS_NAMES)}

    old_train = read_lines(os.path.join(args.data_dir, "train.txt"))
    old_val = read_lines(os.path.join(args.data_dir, "val.txt"))
    line_of = {}
    for l in old_train + old_val:
        line_of[Path(l).stem] = l   # last occurrence wins; the two files shouldn't overlap
    old_train_stems = [Path(l).stem for l in old_train]
    old_val_stems = [Path(l).stem for l in old_val]

    pool_stems = [s for s in line_of if s in label_of]
    print("Pooled train+val: %d listed images, %d with a label row (%d dropped)"
          % (len(line_of), len(pool_stems), len(line_of) - len(pool_stems)))

    y_pool = np.array([cls[label_of[s]] for s in pool_stems])
    prefix = lambda s: s.split("_")[0]
    g_pool = np.array([prefix(s) for s in pool_stems])
    print("Pool: %d images, %d classes, %d visit groups (prefixes)" % (len(pool_stems), len(CLASS_NAMES), len(set(g_pool))))

    old_train_prefixes = {prefix(s) for s in old_train_stems}
    old_shared = sum(1 for s in old_val_stems if prefix(s) in old_train_prefixes)
    print("Provider's split: %d val images, %d (%.0f%%) share a visit prefix with train"
          % (len(old_val_stems), old_shared, 100 * old_shared / max(len(old_val_stems), 1)))

    gkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(gkf.split(np.zeros((len(pool_stems), 1)), y_pool, g_pool))
    new_train_stems = [pool_stems[i] for i in tr_idx]
    new_val_stems = [pool_stems[i] for i in va_idx]

    g_tr_new, g_va_new = set(g_pool[tr_idx]), set(g_pool[va_idx])
    assert not (g_tr_new & g_va_new), "a visit group is split across the new train/val -- StratifiedGroupKFold failed its contract"
    print("New clean split: %d train, %d val, 0 shared visit groups (verified above by assertion)"
          % (len(new_train_stems), len(new_val_stems)))

    def counts(stems):
        c = Counter(label_of[s] for s in stems)
        return {k: c.get(k, 0) for k in CLASS_NAMES}

    print("New train class counts:", counts(new_train_stems))
    print("New val class counts:  ", counts(new_val_stems))
    print("(sanity check against the known provider counts: train normal ~8163/12826=64%%, val normal ~420/698=60%%)")

    os.makedirs(args.out, exist_ok=True)
    for name, stems in [("train_clean.txt", new_train_stems), ("val_clean.txt", new_val_stems)]:
        path = os.path.join(args.out, name)
        with open(path, "w") as f:
            f.write("\n".join(line_of[s] for s in stems) + "\n")
        print("Wrote", path, "(%d images)" % len(stems))


if __name__ == "__main__":
    main()
