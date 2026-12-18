# =====================================================================================
# U5 Part B - step 1 (CLUSTER): fine-tune ResNet18 on 1-2x H100, then extract embeddings
#   python finetune_extract.py --images "../../selected_images-001" --data-dir . --out features_ft
# Submit via submit_finetune.sbatch rather than running directly on a login node.
#
# Same leak-free design as the laptop version (laptop/finetune_extract.py):
#   * all ResNet18 layers unfrozen; only train_clean is used for training, val_clean is never
#     touched during fine-tuning; early stopping uses an internal group-aware holdout carved
#     from train_clean; flip+rotation augmentation only, no colour jitter.
#   * the epoch count chosen by the holdout (BEST_EPOCH) is used to retrain once on the FULL
#     train_clean, which becomes the final feature extractor.
#
# What's different here, for 2x Xeon Gold 6426Y (32 cores) / 503 GB RAM / 2x H100 80GB:
#   * bf16 autocast training (H100 tensor cores; no GradScaler needed, unlike fp16)
#   * torch.backends.cudnn.benchmark = True (fixed 224x224 input size -> free speedup)
#   * much larger batch size by default (GPU memory is no longer the bottleneck)
#   * a separate, larger batch size for the no-grad embedding pass (no activations to keep
#     around for backward, so it can run even bigger than the training batch)
#   * more DataLoader workers + pin_memory + persistent_workers, so the H100 isn't data-starved
#     waiting on JPEG decode/resize on this dataset's ~13.5k images
#   * automatic multi-GPU (nn.DataParallel) if more than one GPU is visible (i.e. if the Slurm
#     job requested --gres=gpu:2) -- NOTE: at this model/dataset size a single H100 already
#     finishes fine-tuning in well under a GPU-hour, so the second GPU is a convenience, not a
#     necessity; it's wired up because the hardware is there, not because it's required.
# Outputs (in --out): emb_resnet18_ft.npy (N, 512), meta.npy (N, 9), meta_names.json, stems.npy,
#   resnet18_finetuned.pt (weights, always saved UNWRAPPED, i.e. without a DataParallel prefix),
#   finetune_curve.png (fit vs holdout, per epoch).
# =====================================================================================
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score

SEED = 470
META_NAMES = ["width", "height", "aspect", "file_kb", "mean_r", "mean_g", "mean_b", "brightness", "dark_fraction"]
NORM_MEAN, NORM_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])
EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
])


def read_stems(path):
    with open(path) as f:
        return [Path(l.strip()).stem for l in f if l.strip()]


def metadata_of(img, path):
    w, h = img.size
    small = np.asarray(img.resize((128, 128)), dtype=np.float32)
    lum = small @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return np.array([w, h, w / h, os.path.getsize(path) / 1024.0,
                     small[..., 0].mean(), small[..., 1].mean(), small[..., 2].mean(),
                     lum.mean(), (lum < 20).mean()], dtype=np.float32)


class EarImages(Dataset):
    """Images + integer label, for training/evaluating the classifier head."""
    def __init__(self, paths, labels, train):
        self.paths, self.labels, self.tf = paths, labels, (TRAIN_TF if train else EVAL_TF)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), int(self.labels[i])


class EarImagesEmbed(Dataset):
    """Images only, for the final feature-extraction pass; also returns the 9 metadata features."""
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        meta = metadata_of(img, p)
        return EVAL_TF(img), torch.from_numpy(meta)


def index_images(images_dir):
    found = {}
    for p in Path(images_dir).rglob("*"):
        if p.suffix.lower() in (".jpeg", ".jpg", ".png") and p.is_file():
            found.setdefault(p.stem, p)
    return found


def select(found, stems):
    paths, kept = [], []
    for s in stems:
        if s in found:
            paths.append(str(found[s])); kept.append(s)
    return paths, kept


def make_loader(dataset, batch, shuffle, workers):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                       pin_memory=True, persistent_workers=(workers > 0))


def build_model(device):
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, 8)
    return model.to(device)


def maybe_data_parallel(model):
    n_gpu = torch.cuda.device_count()
    if n_gpu > 1:
        print("Using %d GPUs via DataParallel" % n_gpu)
        model = nn.DataParallel(model)
    return model


def unwrap(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def run_epoch(model, loader, device, loss_fn, optimizer=None, use_amp=False):
    """One pass; trains if optimizer is given, else just evaluates. Returns (mean_loss, balanced_accuracy)."""
    train = optimizer is not None
    model.train(train)
    total_loss, n, preds, trues = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * len(y); n += len(y)
            preds.append(logits.argmax(1).detach().cpu().numpy()); trues.append(y.cpu().numpy())
    pred, true = np.concatenate(preds), np.concatenate(trues)
    return total_loss / n, balanced_accuracy_score(true, pred)


def fit_with_early_stopping(model, fit_loader, hold_loader, device, class_weight, lr, max_epochs, patience, use_amp, tag):
    """Trains with early stopping on hold_loader's balanced accuracy. Returns (history_df, best_epoch)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)
    history, best_bal_acc, best_epoch, wait = [], -1.0, 0, 0
    for epoch in range(1, max_epochs + 1):
        fit_loss, fit_bal = run_epoch(model, fit_loader, device, loss_fn, optimizer, use_amp)
        hold_loss, hold_bal = run_epoch(model, hold_loader, device, loss_fn, None, use_amp)
        history.append({"epoch": epoch, "fit_loss": fit_loss, "fit_bal_acc": fit_bal,
                         "holdout_loss": hold_loss, "holdout_bal_acc": hold_bal})
        print("[%s] epoch %2d | fit loss %.3f bal_acc %.3f | holdout loss %.3f bal_acc %.3f" %
              (tag, epoch, fit_loss, fit_bal, hold_loss, hold_bal))
        if hold_bal > best_bal_acc + 1e-4:
            best_bal_acc, best_epoch, wait = hold_bal, epoch, 0
        else:
            wait += 1
            if wait >= patience:
                print("[%s] early stopping at epoch %d (best epoch %d, holdout bal_acc %.3f)" % (tag, epoch, best_epoch, best_bal_acc))
                break
    return pd.DataFrame(history), best_epoch


def class_weight_tensor(y, K, device):
    counts = np.bincount(y, minlength=K).astype(np.float64)
    w = counts.sum() / (K * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune ResNet18 on the clean train split, then extract embeddings (H100 cluster)")
    ap.add_argument("--images", required=True, help="folder with the .jpeg images (searched recursively)")
    ap.add_argument("--data-dir", default=".", help="folder with multilabel.csv, train_clean.txt, val_clean.txt")
    ap.add_argument("--out", default="features_ft")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256, help="training batch size (H100 80GB has plenty of headroom)")
    ap.add_argument("--embed-batch", type=int, default=512, help="batch size for the no-grad embedding pass")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=16, help="DataLoader workers; match --cpus-per-task in the sbatch script")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 2 epochs: fast end-to-end dry run")
    args = ap.parse_args()

    torch.manual_seed(SEED); np.random.seed(SEED)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    torch.backends.cudnn.benchmark = True   # fixed 224x224 input -> lets cuDNN pick fast kernels
    print("Device:", device, "| GPUs visible:", torch.cuda.device_count() if device == "cuda" else 0,
          "| bf16 autocast:", use_amp)
    print("Note: GPU convolutions aren't bit-exact even when seeded -- reproducible 'enough' for this "
          "course's bar, not bit-identical.")

    labels = pd.read_csv(os.path.join(args.data_dir, "multilabel.csv"))
    labels["stem"] = labels["fileName"].map(lambda f: Path(f).stem)
    label_of = dict(zip(labels["stem"], labels["advanced"]))
    CLASS_NAMES = sorted(labels["advanced"].unique())
    cls = {c: i for i, c in enumerate(CLASS_NAMES)}
    K = len(CLASS_NAMES)

    tr_stems_all = read_stems(os.path.join(args.data_dir, "train_clean.txt"))
    va_stems_all = read_stems(os.path.join(args.data_dir, "val_clean.txt"))
    found = index_images(args.images)
    tr_paths, tr_stems = select(found, tr_stems_all)
    va_paths, va_stems = select(found, va_stems_all)
    print("train_clean: listed %d, found %d | val_clean: listed %d, found %d" %
          (len(tr_stems_all), len(tr_stems), len(va_stems_all), len(va_stems)))
    assert tr_stems and va_stems, "no images found: check --images"

    if args.smoke:
        tr_paths, tr_stems = tr_paths[:160], tr_stems[:160]
        va_paths, va_stems = va_paths[:40], va_stems[:40]
        args.epochs = min(args.epochs, 2)
        print("--smoke: using %d train / %d val images, %d epoch(s)" % (len(tr_paths), len(va_paths), args.epochs))

    y_tr = np.array([cls[label_of[s]] for s in tr_stems])
    prefix = lambda s: s.split("_")[0]
    g_tr = np.array([prefix(s) for s in tr_stems])

    # internal early-stopping holdout, carved from train_clean only (val_clean untouched here)
    gkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_idx, hold_idx = next(gkf.split(np.zeros((len(tr_stems), 1)), y_tr, g_tr))
    assert not (set(g_tr[fit_idx]) & set(g_tr[hold_idx])), "a visit leaked into both the fit set and the holdout"
    print("Internal split for early stopping: %d fit, %d holdout (carved from train_clean only)" % (len(fit_idx), len(hold_idx)))

    # Stage 1: fit on the internal fit-set, early-stop on the internal holdout
    fit_ds = EarImages([tr_paths[i] for i in fit_idx], y_tr[fit_idx], train=True)
    hold_ds = EarImages([tr_paths[i] for i in hold_idx], y_tr[hold_idx], train=False)
    fit_loader = make_loader(fit_ds, args.batch, True, args.workers)
    hold_loader = make_loader(hold_ds, args.batch, False, args.workers)

    model = maybe_data_parallel(build_model(device))
    cw_fit = class_weight_tensor(y_tr[fit_idx], K, device)
    history, best_epoch = fit_with_early_stopping(model, fit_loader, hold_loader, device, cw_fit,
                                                   args.lr, args.epochs, args.patience, use_amp, "stage1")

    plt.figure(figsize=(6, 4))
    plt.plot(history.epoch, history.fit_bal_acc, "o-", label="fit")
    plt.plot(history.epoch, history.holdout_bal_acc, "s-", label="holdout")
    plt.axvline(best_epoch, color="gray", linestyle="--", label="best epoch (%d)" % best_epoch)
    plt.xlabel("epoch"); plt.ylabel("balanced accuracy"); plt.title("Fine-tuning: fit vs internal holdout")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(args.out, "finetune_curve.png"), dpi=120); plt.close()

    # Stage 2: retrain on the FULL train_clean for exactly best_epoch epochs -- the final model
    print("Retraining on the full train_clean for %d epoch(s) (the holdout-chosen best_epoch)" % best_epoch)
    full_ds = EarImages(tr_paths, y_tr, train=True)
    full_loader = make_loader(full_ds, args.batch, True, args.workers)
    final_model = maybe_data_parallel(build_model(device))
    optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight_tensor(y_tr, K, device))
    for epoch in range(1, best_epoch + 1):
        fit_loss, fit_bal = run_epoch(final_model, full_loader, device, loss_fn, optimizer, use_amp)
        print("[final] epoch %2d | loss %.3f bal_acc %.3f" % (epoch, fit_loss, fit_bal))

    # save + reload UNWRAPPED (no "module." prefix), so the extraction pass is single-GPU and simple
    raw_state = unwrap(final_model).state_dict()
    torch.save(raw_state, os.path.join(args.out, "resnet18_finetuned.pt"))
    extractor = build_model(device)
    extractor.load_state_dict(raw_state)
    extractor.fc = nn.Identity()
    extractor.eval().to(device)

    all_paths = tr_paths + va_paths
    all_stems = tr_stems + va_stems
    embed_loader = make_loader(EarImagesEmbed(all_paths), args.embed_batch, False, args.workers)
    embs, metas, done, t0 = [], [], 0, time.time()
    with torch.no_grad():
        for x, m in embed_loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = extractor(x.to(device, non_blocking=True))
            embs.append(out.float().cpu().numpy().astype(np.float32))
            metas.append(m.numpy())
            done += len(x)
            if done % (args.embed_batch * 20) < args.embed_batch or done == len(all_paths):
                print("  %5d / %d images (%.0f s)" % (done, len(all_paths), time.time() - t0))
    emb, meta = np.concatenate(embs), np.concatenate(metas)
    assert np.isfinite(emb).all(), "NaN in fine-tuned embeddings"
    np.save(os.path.join(args.out, "emb_resnet18_ft.npy"), emb)
    np.save(os.path.join(args.out, "meta.npy"), meta)
    np.save(os.path.join(args.out, "stems.npy"), np.array(all_stems))
    with open(os.path.join(args.out, "meta_names.json"), "w") as f:
        json.dump(META_NAMES, f)
    print("Saved:", emb.shape, meta.shape, "->", args.out)


if __name__ == "__main__":
    main()
