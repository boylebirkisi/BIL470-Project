# =====================================================================================
# Final report: every method of the term on the same split, plus the error analysis
#   python final_analysis.py --features features_ft --data-dir . --out out
# Run from a folder holding this script, features_ft/ (U5: emb_resnet18_ft.npy, stems.npy, meta.npy,
# resnet18_finetuned.pt), multilabel.csv, train_clean.txt and val_clean.txt (the U5 visit-level split).
# Writes to --out: final_results.json (every number of the report) and val_predictions.csv
# (one row per validation image, one column per method). No images are read or written.
# CPU only. Runtime: about 5 min on a 12-core laptop (most of it the decision-tree grid).
#
# What is refitted, and how each setting is chosen (the same procedure as the week that introduced it):
#   kNN, logistic regression, decision tree : the U5 grids, re-searched here by visit-grouped
#                                             StratifiedGroupKFold(5, seed 470) on train, scored on balanced accuracy
#   random forest, gradient boosting        : the U5 grouped-CV selection (400 trees, class_weight=balanced;
#                                             HistGB lr 0.1, 300 iterations), refitted (the curves: HW5/U5_part_b.py)
#   RBF SVM                                 : the U6 grouped-CV selection (C=8, gamma=scale, class_weight=balanced),
#                                             refitted (the grid: HW6/U6_part_b.py)
#   MLP                                     : the U8 grouped-CV selection (hidden 128-64, dropout 0.3, Adam 3e-4,
#                                             unweighted CE, 22 epochs), refitted (the search: HW8/U8_part_b.py)
#   deep method                             : the U5 fine-tuned ResNet18 with its own linear head; the saved
#                                             embeddings are that head's input, so its logits are fc(embedding)
# The validation set is touched once per method, for the report. The 3,900-image test set is not used.
# =====================================================================================
import argparse, copy, json, os, platform, random, time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix,
                             precision_recall_fscore_support)

ap = argparse.ArgumentParser(description="Final report: all methods on the same split + error analysis")
ap.add_argument("--features", default="features_ft")
ap.add_argument("--data-dir", default=".", help="folder with multilabel.csv, train_clean.txt, val_clean.txt")
ap.add_argument("--out", default="out")
ap.add_argument("--jobs", type=int, default=-1, help="parallel jobs for scikit-learn (-1 = all cores)")
ap.add_argument("--threads", type=int, default=4, help="torch CPU threads for the MLP")
ap.add_argument("--boot", type=int, default=2000, help="paired bootstrap resamples")
ap.add_argument("--quick", action="store_true", help="smoke test only: tiny grids, fewer trees and epochs")
args = ap.parse_args()

SEED = 470
OUT = args.out
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(args.threads)
T0 = time.time()
stamp = lambda: "[%5.0f s]" % (time.time() - T0)
r4 = lambda v: None if v is None else round(float(v), 4)
ENV = {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
       "torch": torch.__version__, "pandas": pd.__version__, "cpus": os.cpu_count(), "quick": args.quick}
print("versions:", ENV)
if args.quick:
    print("WARNING: --quick smoke test; the numbers are NOT the report's numbers")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------- 1. data, labels, groups (as in U5-U10)
emb = np.load(os.path.join(args.features, "emb_resnet18_ft.npy")).astype(np.float32)
stems_all = [str(s) for s in np.load(os.path.join(args.features, "stems.npy"), allow_pickle=True)]
row = {s: i for i, s in enumerate(stems_all)}
labels = pd.read_csv(os.path.join(args.data_dir, "multilabel.csv"))
labels["stem"] = labels["fileName"].map(lambda f: Path(f).stem)
label_of = dict(zip(labels["stem"], labels["advanced"]))
CLASS_NAMES = sorted(labels["advanced"].unique())
cls = {c: i for i, c in enumerate(CLASS_NAMES)}
K = len(CLASS_NAMES)
LAB = np.arange(K)


def read_stems(p):
    with open(os.path.join(args.data_dir, p)) as f:
        return [Path(l.strip()).stem for l in f if l.strip()]


def build(name):
    listed = read_stems(name)
    keep = [s for s in listed if s in row and s in label_of]
    print("%-16s listed %d, kept %d, dropped %d" % (name, len(listed), len(keep), len(listed) - len(keep)))
    return emb[[row[s] for s in keep]], np.array([cls[label_of[s]] for s in keep]), keep


X_tr, y_tr, st_tr = build("train_clean.txt")
X_va, y_va, st_va = build("val_clean.txt")
assert not set(st_tr) & set(st_va), "same image in train and val"
prefix = lambda s: s.split("_")[0]
g_tr = np.array([prefix(s) for s in st_tr])
SHARED = int(sum(prefix(s) in set(g_tr) for s in st_va))
print("Classes:", cls)
print("train groups (visits): %d | val images with a visit seen in train: %d/%d (should be 0)"
      % (len(set(g_tr)), SHARED, len(st_va)))
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_tr, y_tr, g_tr))
assert all(not set(g_tr[a]) & set(g_tr[b]) for a, b in folds), "a visit is split across folds"
DATA = {"classes": CLASS_NAMES, "n_train": len(y_tr), "n_val": len(y_va), "train_visits": len(set(g_tr)),
        "val_visits": len(set(prefix(s) for s in st_va)), "val_shared_visits": SHARED,
        "train_counts": {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(y_tr).items())},
        "val_counts": {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(y_va).items())}}

# ---------------------------------------------------------------- 2. the methods
Q = args.quick
GRID_DEPTH = [2, 8, None] if Q else [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, None]
GRID_LEAF = [1, 20] if Q else [1, 5, 20, 50]
GRID_LR_C = [1e-2, 1.0] if Q else [1e-3, 1e-2, 1e-1, 1.0]
GRID_KNN = ({"m__n_neighbors": [5, 15], "m__weights": ["uniform"], "m__metric": ["euclidean", "cosine"]} if Q else
            {"m__n_neighbors": [1, 5, 15, 31], "m__weights": ["uniform", "distance"], "m__metric": ["euclidean", "cosine"]})
models, preds, fit_time, chosen, cv_score = {}, {}, {}, {}, {}


def timed(name, fn):
    t = time.time(); out = fn(); fit_time[name] = time.time() - t
    print(stamp(), "%-5s fitted in %.1f s" % (name, fit_time[name]))
    return out


# kNN, LR, tree: the U5 grids, re-searched on grouped CV (balanced accuracy)
def search_knn():
    s = GridSearchCV(Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(algorithm="brute"))]), GRID_KNN,
                     scoring="balanced_accuracy", cv=folds, n_jobs=args.jobs).fit(X_tr, y_tr)
    chosen["knn"] = {k.replace("m__", ""): v for k, v in s.best_params_.items()}; cv_score["knn"] = s.best_score_
    return s.best_estimator_


def search_lr():
    s = GridSearchCV(Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=3000, random_state=SEED))]),
                     {"m__C": GRID_LR_C, "m__class_weight": [None, "balanced"]},
                     scoring="balanced_accuracy", cv=folds, n_jobs=args.jobs).fit(X_tr, y_tr)
    chosen["lr"] = {k.replace("m__", ""): v for k, v in s.best_params_.items()}; cv_score["lr"] = s.best_score_
    return s.best_estimator_


def search_tree():
    s1 = GridSearchCV(DecisionTreeClassifier(criterion="entropy", random_state=SEED),
                      {"max_depth": GRID_DEPTH, "class_weight": [None, "balanced"]}, scoring="balanced_accuracy",
                      cv=folds, n_jobs=args.jobs).fit(X_tr, y_tr)
    s2 = GridSearchCV(DecisionTreeClassifier(criterion="entropy", random_state=SEED, **s1.best_params_),
                      {"min_samples_leaf": GRID_LEAF}, scoring="balanced_accuracy", cv=folds, n_jobs=args.jobs).fit(X_tr, y_tr)
    chosen["tree"] = {"criterion": "entropy", **s1.best_params_, **s2.best_params_}; cv_score["tree"] = s2.best_score_
    return DecisionTreeClassifier(**chosen["tree"], random_state=SEED).fit(X_tr, y_tr)


models["knn"] = timed("knn", search_knn)
models["lr"] = timed("lr", search_lr)
models["tree"] = timed("tree", search_tree)

# RF, GB, SVM: the settings their weeks selected by grouped CV, refitted on all of train
chosen["rf"] = {"n_estimators": 50 if Q else 400, "class_weight": "balanced"}
chosen["gb"] = {"learning_rate": 0.1, "max_iter": 30 if Q else 300, "early_stopping": False}
chosen["svm"] = {"kernel": "rbf", "C": 8.0, "gamma": "scale", "class_weight": "balanced"}
models["rf"] = timed("rf", lambda: RandomForestClassifier(**chosen["rf"], random_state=SEED, n_jobs=args.jobs).fit(X_tr, y_tr))
models["gb"] = timed("gb", lambda: HistGradientBoostingClassifier(**chosen["gb"], random_state=SEED).fit(X_tr, y_tr))
models["svm"] = timed("svm", lambda: Pipeline([("s", StandardScaler()), ("m", SVC(**chosen["svm"]))]).fit(X_tr, y_tr))
for name in ("knn", "lr", "tree", "rf", "gb", "svm"):
    preds[name] = models[name].predict(X_va)
train_pred = {name: models[name].predict(X_tr) for name in ("knn", "lr", "tree", "rf", "gb", "svm")}


# MLP: U8's selected setting, the same training loop (U8_part_b.py train(), no early-stopping set)
class MLP(nn.Module):
    def __init__(self, d, n_out, hidden, dropout):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_out))

    def forward(self, x):
        return self.net(x)


chosen["mlp"] = {"hidden": [128, 64], "dropout": 0.3, "lr": 3e-4, "class_weight": "none", "epochs": 2 if Q else 22,
                 "batch_size": 256, "optimizer": "Adam", "loss": "CrossEntropyLoss"}


def fit_mlp(seed):
    c = chosen["mlp"]
    set_seed(seed)
    sc = StandardScaler().fit(X_tr)
    Zt, Zv = sc.transform(X_tr).astype(np.float32), sc.transform(X_va).astype(np.float32)
    m = MLP(X_tr.shape[1], K, c["hidden"], c["dropout"])
    opt = torch.optim.Adam(m.parameters(), lr=c["lr"])
    loss_fn = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.tensor(Zt), torch.tensor(y_tr, dtype=torch.long)), batch_size=c["batch_size"],
                    shuffle=True, generator=torch.Generator().manual_seed(seed))
    for _ in range(c["epochs"]):
        m.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = loss_fn(m(xb), yb); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(Zv)).argmax(1).numpy(), m(torch.tensor(Zt)).argmax(1).numpy()


preds["mlp"], train_pred["mlp"] = timed("mlp", lambda: fit_mlp(SEED))

# deep method: the fine-tuned ResNet18's own linear head
sd = torch.load(os.path.join(args.features, "resnet18_finetuned.pt"), map_location="cpu", weights_only=True)
W, b = sd["fc.weight"].numpy(), sd["fc.bias"].numpy()
assert W.shape == (K, X_tr.shape[1]), "the ResNet head does not match the 8 classes / 512-d embeddings"
logits_va = X_va @ W.T + b
P_deep = np.exp(logits_va - logits_va.max(1, keepdims=True)); P_deep /= P_deep.sum(1, keepdims=True)
preds["deep"] = P_deep.argmax(1)
train_pred["deep"] = (X_tr @ W.T + b).argmax(1)
fit_time["deep"] = None
chosen["deep"] = {"backbone": "ResNet18, ImageNet weights, all layers fine-tuned on train (U5)", "input": "224x224",
                  "head": "linear 512 -> 8", "loss": "class-weighted cross-entropy", "optimizer": "Adam lr 1e-4, wd 1e-4"}
N_PARAMS = {"deep": int(sum(v.numel() for k, v in sd.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked")))),
            "mlp": int(sum(p.numel() for p in MLP(X_tr.shape[1], K, [128, 64], 0.3).parameters()))}

METHODS = ["knn", "lr", "tree", "rf", "gb", "svm", "mlp", "deep"]
NAMES = {"knn": "kNN", "lr": "Logistic regression", "tree": "Decision tree", "rf": "Random forest",
         "gb": "Gradient boosting", "svm": "SVM (RBF)", "mlp": "MLP", "deep": "Fine-tuned ResNet18 (deep)"}

# ---------------------------------------------------------------- 3. metrics + reproduction check
# the numbers recorded in the weekly part_b_form.json files (U5, U6, U8, U10); None = never stored
REF = {"knn": {"bal": 0.8112, "f1": 0.7686, "src": "U5 (bal), U6 refit (F1)"},
       "lr": {"bal": 0.819, "f1": None, "src": "U5"},
       "tree": {"bal": 0.7566, "f1": 0.6718, "src": "U5 (bal), U6 refit (F1)"},
       "rf": {"bal": 0.8045, "f1": 0.7957, "src": "U5"},
       "gb": {"bal": 0.7767, "f1": 0.8053, "src": "U5"},
       "svm": {"bal": 0.804, "f1": 0.8247, "src": "U6"},
       "mlp": {"bal": 0.7639, "f1": 0.7757, "src": "U8"},
       "deep": {"bal": 0.8042, "f1": 0.7424, "src": "U8/U10"}}


def metrics(y, p):
    return {"balanced_accuracy": balanced_accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=LAB, zero_division=0),
            "accuracy": accuracy_score(y, p)}


RES, REPRO = {}, {}
for m in METHODS:
    v, t = metrics(y_va, preds[m]), metrics(y_tr, train_pred[m])
    P, R, F, S = precision_recall_fscore_support(y_va, preds[m], labels=LAB, zero_division=0)
    RES[m] = {"name": NAMES[m], **{k: r4(x) for k, x in v.items()},
              "train_balanced_accuracy": r4(t["balanced_accuracy"]), "train_macro_f1": r4(t["macro_f1"]),
              "per_class": {CLASS_NAMES[k]: {"precision": r4(P[k]), "recall": r4(R[k]), "f1": r4(F[k]), "n": int(S[k])} for k in LAB},
              "confusion": confusion_matrix(y_va, preds[m], labels=LAB).tolist(),
              "hyperparameters": chosen[m], "cv_balanced_accuracy": r4(cv_score.get(m)), "fit_time_s": r4(fit_time[m])}
    REPRO[m] = {"source": REF[m]["src"]}
    for key, mk in (("bal", "balanced_accuracy"), ("f1", "macro_f1")):
        ref = REF[m][key]
        REPRO[m][mk] = {"recorded": ref, "now": r4(v[mk]),
                        "status": "not recorded" if ref is None else ("match" if abs(v[mk] - ref) < 5e-4 else "MISMATCH"),
                        "delta": None if ref is None else r4(v[mk] - ref)}
    print(stamp(), "%-28s val bal %.4f  F1 %.4f  acc %.4f | train bal %.4f | recorded bal %s F1 %s -> %s / %s"
          % (NAMES[m], v["balanced_accuracy"], v["macro_f1"], v["accuracy"], t["balanced_accuracy"],
             REF[m]["bal"], REF[m]["f1"], REPRO[m]["balanced_accuracy"]["status"], REPRO[m]["macro_f1"]["status"]))

# seed spread of the MLP (the only stochastic learner besides RF/GB, which were fixed-seed in their weeks)
MLP_SEEDS = {s: r4(metrics(y_va, fit_mlp(s)[0])["balanced_accuracy"]) for s in range(SEED, SEED + (2 if Q else 5))}
print(stamp(), "MLP val balanced accuracy over seeds:", MLP_SEEDS)

# ---------------------------------------------------------------- 4. paired bootstrap (same resamples for every method)
rng = np.random.RandomState(SEED)
IDX = rng.randint(0, len(y_va), size=(args.boot, len(y_va)))


def fast_scores(y, p):
    """balanced accuracy and macro F1 from the confusion matrix (identical to sklearn's for K fixed labels)."""
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)
    tp, true_n, pred_n = np.diag(cm), cm.sum(1), cm.sum(0)
    rec = np.divide(tp, true_n, out=np.zeros(K), where=true_n > 0)
    prec = np.divide(tp, pred_n, out=np.zeros(K), where=pred_n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return rec[true_n > 0].mean(), f1.mean()


for m in METHODS:   # the fast path must agree with sklearn on the full set
    fb, ff = fast_scores(y_va, preds[m])
    assert abs(fb - balanced_accuracy_score(y_va, preds[m])) < 1e-9 and abs(ff - f1_score(y_va, preds[m], average="macro", labels=LAB, zero_division=0)) < 1e-9
BOOT = {m: np.array([fast_scores(y_va[i], preds[m][i]) for i in IDX]) for m in METHODS}   # (B, 2): bal, f1


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5]); return [r4(lo), r4(hi)]


BOOTSTRAP = {"resamples": args.boot, "seed": SEED, "per_method": {}, "vs_lr_balanced_accuracy": {}, "vs_svm_macro_f1": {},
             "deep_vs": {}}
for m in METHODS:
    BOOTSTRAP["per_method"][m] = {"balanced_accuracy_ci95": ci(BOOT[m][:, 0]), "macro_f1_ci95": ci(BOOT[m][:, 1])}
    d_bal = BOOT[m][:, 0] - BOOT["lr"][:, 0]; d_f1 = BOOT[m][:, 1] - BOOT["svm"][:, 1]
    BOOTSTRAP["vs_lr_balanced_accuracy"][m] = {"diff": r4(RES[m]["balanced_accuracy"] - RES["lr"]["balanced_accuracy"]), "ci95": ci(d_bal),
                                               "p_better": r4(np.mean(d_bal > 0))}
    BOOTSTRAP["vs_svm_macro_f1"][m] = {"diff": r4(RES[m]["macro_f1"] - RES["svm"]["macro_f1"]), "ci95": ci(d_f1),
                                       "p_better": r4(np.mean(d_f1 > 0))}
    if m != "deep":
        db, df = BOOT["deep"][:, 0] - BOOT[m][:, 0], BOOT["deep"][:, 1] - BOOT[m][:, 1]
        BOOTSTRAP["deep_vs"][m] = {"balanced_accuracy": {"diff": r4(RES["deep"]["balanced_accuracy"] - RES[m]["balanced_accuracy"]), "ci95": ci(db)},
                                   "macro_f1": {"diff": r4(RES["deep"]["macro_f1"] - RES[m]["macro_f1"]), "ci95": ci(df)}}
# how often each method is ranked first, per metric, over the resamples (ranking stability)
for j, key in ((0, "balanced_accuracy"), (1, "macro_f1")):
    S = np.stack([BOOT[m][:, j] for m in METHODS], 1)
    win = Counter(np.array(METHODS)[S.argmax(1)])
    BOOTSTRAP["rank1_share_" + key] = {m: r4(win.get(m, 0) / args.boot) for m in METHODS}
print(stamp(), "bootstrap done:", {k: BOOTSTRAP[k] for k in ("rank1_share_balanced_accuracy", "rank1_share_macro_f1")})

# ---------------------------------------------------------------- 5. error analysis
E = np.stack([preds[m] != y_va for m in METHODS], 1)          # (n_val, 8) error indicator
n_wrong = E.sum(1)
overlap = {"hist_all": np.bincount(n_wrong, minlength=len(METHODS) + 1).tolist(),
           "hist_by_class": {CLASS_NAMES[k]: np.bincount(n_wrong[y_va == k], minlength=len(METHODS) + 1).tolist() for k in LAB},
           "oracle_accuracy_any_correct": r4(np.mean(n_wrong < len(METHODS))),
           "all_wrong": int((n_wrong == len(METHODS)).sum()), "all_right": int((n_wrong == 0).sum())}
# images every method gets wrong: true class -> most common wrong prediction across methods
hard = np.where(n_wrong == len(METHODS))[0]
hard_pairs = Counter()
for i in hard:
    pm = Counter(int(preds[m][i]) for m in METHODS).most_common(1)[0][0]
    hard_pairs[(CLASS_NAMES[y_va[i]], CLASS_NAMES[pm])] += 1
overlap["all_wrong_pairs"] = [{"true": a, "pred": p, "n": n} for (a, p), n in hard_pairs.most_common()]
# do all methods agree on WHICH wrong class? among images all get wrong, share where every method predicts the same label
overlap["all_wrong_same_label"] = int(sum(len({int(preds[m][i]) for m in METHODS}) == 1 for i in hard))

# pairwise: Jaccard overlap of error sets, and prediction disagreement
J = np.zeros((len(METHODS), len(METHODS))); D = np.zeros_like(J)
for a in range(len(METHODS)):
    for c in range(len(METHODS)):
        inter, union = (E[:, a] & E[:, c]).sum(), (E[:, a] | E[:, c]).sum()
        J[a, c] = inter / union if union else 1.0
        D[a, c] = np.mean(preds[METHODS[a]] != preds[METHODS[c]])
offdiag = ~np.eye(len(METHODS), dtype=bool)
overlap["jaccard"] = np.round(J, 4).tolist(); overlap["disagreement"] = np.round(D, 4).tolist()
overlap["mean_jaccard"] = r4(J[offdiag].mean()); overlap["mean_disagreement"] = r4(D[offdiag].mean())

# confused pairs, summed over all methods (counts of true -> predicted)
C = sum(np.array(RES[m]["confusion"]) for m in METHODS)
pairs = [(CLASS_NAMES[i], CLASS_NAMES[j], int(C[i, j]), r4(C[i, j] / C[i].sum())) for i in LAB for j in LAB if i != j and C[i, j] > 0]
pairs.sort(key=lambda t: -t[2])
overlap["top_confusions_all_methods"] = [{"true": a, "pred": p, "count_over_8_methods": n, "row_rate": r} for a, p, n, r in pairs[:10]]
# per method: the row rate of the two pairs Stage 2 named (serous otitis -> normal, acute otitis -> serous otitis)
def rate(m, a, p):
    cm = np.array(RES[m]["confusion"]); i, j = cls[a], cls[p]
    return r4(cm[i, j] / cm[i].sum()) if cm[i].sum() else None
overlap["named_pairs"] = {m: {"serousOtitis->normal": rate(m, "serousOtitis", "normal"),
                              "acuteOtitis->serousOtitis": rate(m, "acuteOtitis", "serousOtitis")}
                          for m in METHODS} if {"serousOtitis", "normal", "acuteOtitis"} <= set(cls) else {}

# post hoc only (no setting chosen on val): majority vote of the 8 methods, ties -> the deep head
V = np.stack([preds[m] for m in METHODS], 1)
vote = np.array([np.bincount(r, minlength=K).argmax() if np.bincount(r, minlength=K).max() > np.sort(np.bincount(r, minlength=K))[-2]
                 else preds["deep"][i] for i, r in enumerate(V)])
overlap["majority_vote_post_hoc"] = {k: r4(x) for k, x in metrics(y_va, vote).items()}

# deep head confidence: accuracy by confidence bin, and expected calibration error (10 equal-width bins)
conf = P_deep.max(1); correct = preds["deep"] == y_va
edges = np.linspace(0, 1, 11); ece = 0.0; bins = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (conf > lo) & (conf <= hi)
    if s.any():
        ece += s.mean() * abs(correct[s].mean() - conf[s].mean())
        bins.append({"lo": r4(lo), "hi": r4(hi), "n": int(s.sum()), "accuracy": r4(correct[s].mean()), "mean_conf": r4(conf[s].mean())})
q = np.quantile(conf, [0.25, 0.75])
CONF = {"ece_10bins": r4(ece), "bins": bins, "mean_conf_correct": r4(conf[correct].mean()), "mean_conf_wrong": r4(conf[~correct].mean()),
        "acc_bottom_quartile": r4(correct[conf <= q[0]].mean()), "acc_top_quartile": r4(correct[conf >= q[1]].mean()),
        "deep_conf_vs_n_wrong_spearman": r4(pd.Series(conf).corr(pd.Series(n_wrong), method="spearman"))}
print(stamp(), "errors: all-wrong %d, all-right %d, oracle %.3f, mean Jaccard %.3f | deep ECE %.3f"
      % (overlap["all_wrong"], overlap["all_right"], overlap["oracle_accuracy_any_correct"], overlap["mean_jaccard"], CONF["ece_10bins"]))

# ---------------------------------------------------------------- 6. write
pd.DataFrame({"stem": st_va, "true": [CLASS_NAMES[k] for k in y_va],
              **{m: [CLASS_NAMES[k] for k in preds[m]] for m in METHODS},
              "deep_confidence": np.round(conf, 4), "n_methods_wrong": n_wrong}).to_csv(os.path.join(OUT, "val_predictions.csv"), index=False)
FINAL = {"env": ENV, "seed": SEED, "data": DATA, "methods": METHODS, "results": RES, "reproduction": REPRO,
         "n_parameters": N_PARAMS, "mlp_seed_balanced_accuracy": MLP_SEEDS, "bootstrap": BOOTSTRAP,
         "errors": overlap, "deep_confidence": CONF, "runtime_s": r4(time.time() - T0)}
with open(os.path.join(OUT, "final_results.json"), "w", encoding="utf-8") as f:
    json.dump(FINAL, f, ensure_ascii=False, indent=2)
mism = [(m, k) for m in METHODS for k in ("balanced_accuracy", "macro_f1") if REPRO[m][k]["status"] == "MISMATCH"]
print(stamp(), "reproduction mismatches:", mism if mism else "none")
print(stamp(), "written:", os.path.join(OUT, "final_results.json"), "and val_predictions.csv")
