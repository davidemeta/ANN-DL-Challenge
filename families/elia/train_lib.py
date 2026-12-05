"""Training library for the image-classification experiments (families/elia).

One function, `run_experiment(cfg, data)`, trains a model on the shared folds, evaluates it on the
clean and shifted validation, predicts the test set and saves everything in outputs/<run_name>/.
The baseline (10_baseline.ipynb) is `run_experiment(baseline_config())`; every experiment changes
only a few entries of the configuration ("one thing at a time").

Augmentations are applied on the GPU, on whole batches, with an implementation (PyTorch) and
parameter ranges different from the shifted validation (PIL, fixed plan), so that the model learns a
general robustness and not the exact alteration used to evaluate it.
"""
import sys, os, glob, json, time, math, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# --- find common.py: repo (eda/elia), Mac working copy (elia_pc) or a Kaggle input -----------------
_HERE = Path(__file__).resolve().parent
_cands = [_HERE.parent.parent / "eda" / "elia", _HERE.parent.parent / "elia_pc"]
_cands += [Path(p).parent for p in glob.glob("/kaggle/input/**/common.py", recursive=True)]
sys.path.insert(0, str(next(p for p in _cands if (p / "common.py").exists())))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import timm.optim

import common as C

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"          # bf16 mixed precision on the NVIDIA GPU
# On Windows/WSL the NVIDIA driver does not raise "out of memory" when the GPU is full: it silently spills into
# system RAM ("sysmem fallback") and everything becomes 10-50x slower (notebook 22, phase B: 18 h without finishing).
# Capping PyTorch's allocator just below the physical memory turns that into a normal, immediate OutOfMemoryError.
GPU_MEM_FRACTION = float(os.environ.get("GPU_MEM_FRACTION", "0.9"))
if DEVICE == "cuda" and GPU_MEM_FRACTION < 1:
    torch.cuda.set_per_process_memory_fraction(GPU_MEM_FRACTION)

# where to write: next to this file if possible, otherwise the Kaggle working directory
BASE_DIR = _HERE if os.access(_HERE, os.W_OK) and not Path("/kaggle/working").exists() else Path("/kaggle/working")
OUT_DIR = BASE_DIR / "outputs"
LOG_FILE = BASE_DIR / "experiments_log.csv"


# ============================================================================ #
# Configuration                                                                #
# ============================================================================ #
def baseline_config(**overrides):
    """The baseline of 10_baseline.ipynb; every key can be overridden."""
    cfg = dict(
        run_name="baseline_convnext_tiny_256",
        note="baseline: dihedral aug only, label smoothing 0.1",
        model="convnext_tiny.fb_in22k_ft_in1k",
        img_size=256,
        epochs=20, batch_size=64, lr=2e-4, weight_decay=0.05, warmup_epochs=1,
        label_smoothing=0.1, drop_path=0.1,
        folds=[0, 1, 2, 3, 4], seed=42, tta=True,
        # --- augmentations (training only); probability 0 = off ---
        hue_p=0.0, hue_max_deg=180.0,                 # hue rotation by U(-max, +max) degrees
        blur_p=0.0, blur_sigma=(0.1, 1.2),            # Gaussian blur, sigma in pixels
        bc_p=0.0, brightness=(0.8, 1.2), contrast=(0.8, 1.2),
        noise_p=0.0, noise_std=(0.0, 0.03),           # additive Gaussian noise, std on the [0, 1] scale
        # --- phase 3b: components of Fatemeh's V4 (all off by default, so older runs are unchanged) ---
        geo_p=0.0, geo_zoom=(0.75, 1.25), geo_shift=0.15,  # free rotation (any angle) + zoom + shift (fraction of half the image)
        sat_p=0.0, saturation=(0.4, 1.8),             # saturation factor around the per-pixel grey
        gain_p=0.0, gains=(0.75, 1.25),               # independent gain per RGB channel (colour cast)
        shuffle_p=0.0,                                # random permutation of the RGB channels
        lines_p=0.0, patch_p=0.0,                     # synthetic coloured lines / rectangles (also act as cutout)
        class_weight_power=0.0,                       # CE class weights (1/frequency)^power; 0 = no weights
        save_models=False,                            # model weights are ~110 MB per fold
        # --- learning curve (notebook 19): train on a stratified fraction of every training fold ---
        train_frac=1.0,                               # 1.0 = all training images (older runs unchanged)
        eval_every=1,                                 # validate every n epochs (and always at the last one)
        # --- notebook 21: keep only the central square of the image (the label is the central galaxy) ---
        center_crop=None,                             # side in px of the central crop; None = whole image
        # --- notebook 22: other model families (ViT / EVA-02) and pseudo-labels (all off by default) ---
        model_kwargs=None,                            # extra arguments for timm.create_model, e.g. {"img_size": 336}
        model_norm=False,                             # normalise with the model's own mean/std (e.g. CLIP) instead of ImageNet
        layer_decay=None,                             # layer-wise lr decay (ViTs): lr x decay^(depth from the top)
        grad_ckpt=False,                              # gradient checkpointing (less memory, ~30% slower)
        pseudo=None,                                  # .npz with test "ids" and soft "probs" (teacher) to add to training
        pseudo_batch=0,                               # pseudo-labelled test images added to every training batch
        # --- fit check: F1 on a stratified subset of the fold's own training images (no augmentation, eval mode) ---
        train_check=600,                              # images per fold; 0 = off. Compared with the validation F1
        predict_batch=128,                            # images per prediction batch (smaller for big ViTs at high resolution)
    )
    cfg.update(overrides)
    return cfg


def v4_config(**overrides):
    """Fatemeh's V4 (Kaggle notebook batchsize4-v4-convnexttiny-sharedsplit) rebuilt in this pipeline.

    Same probabilities and ranges as her notebook. Known differences: hue rotation in HSV (hers: YIQ,
    plus a small ±9° shift on the other half of the images), bf16 instead of fp16, and the random
    dihedral symmetry before the free rotation (equivalent: any angle + flip).
    """
    cfg = baseline_config(
        run_name="v4_repro", note="V4 rebuilt: free rot/zoom/shift, strong colour, strong blur, lines/patches, class weights, 25 ep",
        epochs=25, batch_size=32,
        geo_p=1.0, geo_zoom=(0.75, 1.25), geo_shift=0.15,
        hue_p=0.5, hue_max_deg=180.0,
        sat_p=1.0, saturation=(0.4, 1.8),
        gain_p=0.5, gains=(0.75, 1.25),
        bc_p=1.0, brightness=(0.7, 1.3), contrast=(0.7, 1.4),
        shuffle_p=0.2,
        blur_p=0.5, blur_sigma=(0.3, 2.0),
        noise_p=0.25, noise_std=(0.0, 0.04),
        lines_p=0.3, patch_p=0.3,
        class_weight_power=0.5,
    )
    cfg.update(overrides)
    return cfg


def reference_config(**overrides):
    """Reference after phase 3b (notebook 13): V4 without class weights and without lines/rectangles."""
    cfg = v4_config(run_name="ref_256", note="reference: V4 - class weights - lines/rectangles",
                    class_weight_power=0.0, lines_p=0.0, patch_p=0.0)
    cfg.update(overrides)
    return cfg


def seed_everything(seed):
    seed = int(seed)                 # numpy integers are rejected by random.seed in Python >= 3.11
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ============================================================================ #
# Data                                                                         #
# ============================================================================ #
def _load_many(ids, loader):
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(lambda i: np.asarray(loader(i)), ids)))


_DATA = {}

def load_data(smoke_test=False):
    """Load (once per kernel) the clean training images, their shifted versions and the test ids."""
    key = "smoke" if smoke_test else "full"
    if key in _DATA:
        return _DATA[key]
    folds = pd.read_csv(C.SPLITS / "folds.csv")
    plan = pd.read_csv(C.SPLITS / "val_shift_plan.csv").set_index("id")
    test_ids = pd.read_csv(C.DATA / "sample_submission.csv").id.tolist()
    if smoke_test:
        folds = folds.groupby("fold").head(40).reset_index(drop=True)
        test_ids = test_ids[:32]
    t0 = time.time()
    data = dict(folds=folds, y=folds.label.to_numpy(), test_ids=test_ids,
                X_clean=_load_many(folds.id, C.load_image),
                X_shift=_load_many(folds.id, lambda i: C.load_shifted(i, plan)),
                X_test=None, smoke_test=smoke_test)
    print(f"loaded {len(folds)} training images (+ shifted versions) in {time.time() - t0:.0f}s")
    _DATA[key] = data
    return data


def load_test(data):
    if data["X_test"] is None:
        t0 = time.time()
        data["X_test"] = _load_many(data["test_ids"], C.load_image)
        print(f"loaded {len(data['X_test'])} test images in {time.time() - t0:.0f}s")
    return data["X_test"]


# ============================================================================ #
# Tensors, symmetries, augmentations                                           #
# ============================================================================ #
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def resize(x, img_size):
    """Bilinear resize of a (B, 3, H, W) batch to img_size x img_size (no-op if None or already that size)."""
    if img_size is None or x.shape[-1] == img_size:
        return x
    return F.interpolate(x, size=img_size, mode="bilinear", antialias=True, align_corners=False)


def center_crop(x, size):
    """Central size x size square of a (B, 3, H, W) batch (no-op if size is None or not smaller)."""
    H, W = x.shape[-2:]
    if not size or size >= min(H, W):
        return x
    top, left = (H - size) // 2, (W - size) // 2
    return x[..., top:top + size, left:left + size]


def to_float(x_uint8, img_size, crop=None):
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1] on the device, centre-cropped and resized if needed."""
    x = torch.as_tensor(x_uint8, device=DEVICE).permute(0, 3, 1, 2).float() / 255.0
    return resize(center_crop(x, crop), img_size)


def normalize(x, model=None):
    """ImageNet mean/std, or the model's own (attribute _norm, set by make_model when cfg["model_norm"])."""
    norm = getattr(model, "_norm", None)
    if norm is None:
        return (x - MEAN) / STD
    return (x - norm[0]) / norm[1]


def dihedral(x, k):
    """Symmetry k in 0..7 of a (B, C, H, W) batch: k % 4 quarter turns, flipped if k >= 4."""
    x = torch.rot90(x, k % 4, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if k >= 4 else x


def random_dihedral(x):
    ks = torch.randint(0, 8, (x.shape[0],), device=x.device)
    out = torch.empty_like(x)
    for k in range(8):
        m = ks == k
        if m.any():
            out[m] = dihedral(x[m], k)
    return out


def rgb_to_hsv(x):
    """(B, 3, H, W) RGB in [0, 1] -> h, s, v each (B, H, W), h in [0, 1)."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    safe = torch.where(delta > 0, delta, torch.ones_like(delta))
    h = torch.where(maxc == r, ((g - b) / safe) % 6,
        torch.where(maxc == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6
    h = torch.where(delta > 0, h, torch.zeros_like(h)) % 1.0
    s = torch.where(maxc > 0, delta / torch.where(maxc > 0, maxc, torch.ones_like(maxc)), torch.zeros_like(maxc))
    return h, s, maxc


def hsv_to_rgb(h, s, v):
    """Inverse of rgb_to_hsv: h, s, v (B, H, W) -> (B, 3, H, W)."""
    h6 = (h % 1.0) * 6
    i = torch.floor(h6)
    f = h6 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i = i.long() % 6
    r = torch.stack([v, q, p, p, t, v], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    g = torch.stack([t, v, v, q, p, p], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    b = torch.stack([p, p, t, v, v, q], 1).gather(1, i.unsqueeze(1)).squeeze(1)
    return torch.stack([r, g, b], 1)


def rotate_hue(x, deg):
    """Rotate the hue of each image of the batch by deg[i] degrees (saturation and value unchanged)."""
    h, s, v = rgb_to_hsv(x)
    h = (h + (deg / 360.0).view(-1, 1, 1)) % 1.0
    return hsv_to_rgb(h, s, v)


def gaussian_blur(x, sigma, ks=9):
    """Separable Gaussian blur with a different sigma (pixels) for each image of the batch."""
    B, Ch, H, W = x.shape
    r = ks // 2
    coords = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-coords.view(1, -1) ** 2 / (2 * sigma.view(-1, 1) ** 2))
    k = k / k.sum(1, keepdim=True)                                   # (B, ks)
    k = k.repeat_interleave(Ch, 0)                                   # (B*Ch, ks)
    y = x.reshape(1, B * Ch, H, W)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(B * Ch, 1, 1, ks), groups=B * Ch)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(B * Ch, 1, ks, 1), groups=B * Ch)
    return y.view(B, Ch, H, W)


def _pick(n, p, device):
    return torch.rand(n, device=device) < p


def _uniform(n, lo, hi, device):
    return lo + (hi - lo) * torch.rand(n, device=device)


def random_affine(x, zoom=(0.75, 1.25), shift=0.15):
    """Rotation by any angle, zoom (log-uniform) and shift, as one bilinear resampling with reflected borders."""
    B, dev = x.shape[0], x.device
    ang = _uniform(B, 0, 2 * math.pi, dev)
    z = torch.exp(_uniform(B, math.log(zoom[0]), math.log(zoom[1]), dev))   # z > 1 magnifies
    cos, sin = torch.cos(ang) / z, torch.sin(ang) / z
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = cos, -sin, sin, cos
    theta[:, :, 2] = _uniform(2 * B, -shift, shift, dev).view(B, 2)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def draw_artifacts(x, p_line, p_patch):
    """Fatemeh's V4 artifacts: 1-3 thin coloured lines (mostly horizontal) and 1-2 coloured rectangles."""
    B, _, H, W = x.shape
    for b in range(B):
        if random.random() < p_line:
            for _ in range(random.randint(1, 3)):
                col = torch.rand(3, 1, 1, device=x.device) * 1.2
                a, t = random.uniform(0.4, 1.0), random.randint(1, 3)
                if random.random() < 0.8:
                    pos = random.randint(0, H - 3)
                    x[b, :, pos:pos + t, :] = (1 - a) * x[b, :, pos:pos + t, :] + a * col
                else:
                    pos = random.randint(0, W - 3)
                    x[b, :, :, pos:pos + t] = (1 - a) * x[b, :, :, pos:pos + t] + a * col
        if random.random() < p_patch:
            for _ in range(random.randint(1, 2)):
                h, w = random.randint(8, 60), random.randint(8, 60)
                i, j = random.randint(0, H - h), random.randint(0, W - w)
                col, a = torch.rand(3, 1, 1, device=x.device), random.uniform(0.4, 1.0)
                x[b, :, i:i + h, j:j + w] = (1 - a) * x[b, :, i:i + h, j:j + w] + a * col
    return x


def augment(x, cfg):
    """Training augmentations on a (B, 3, H, W) batch in [0, 1].

    Order: geometry -> hue -> saturation -> channel gains -> brightness/contrast -> channel shuffle
           -> blur -> noise -> lines/rectangles -> clamp to [0, 1].
    """
    n, dev = x.shape[0], x.device
    g = lambda key: cfg.get(key, 0.0)          # new keys may be missing in older configs
    if g("geo_p") > 0:
        m = _pick(n, cfg["geo_p"], dev)
        if m.any():
            x[m] = random_affine(x[m], cfg["geo_zoom"], cfg["geo_shift"])
    if cfg["hue_p"] > 0:
        m = _pick(n, cfg["hue_p"], dev)
        if m.any():
            x[m] = rotate_hue(x[m], _uniform(int(m.sum()), -cfg["hue_max_deg"], cfg["hue_max_deg"], dev))
    if g("sat_p") > 0:
        m = _pick(n, cfg["sat_p"], dev)
        if m.any():
            grey = x[m].mean(1, keepdim=True)
            x[m] = grey + (x[m] - grey) * _uniform(int(m.sum()), *cfg["saturation"], dev).view(-1, 1, 1, 1)
    if g("gain_p") > 0:
        m = _pick(n, cfg["gain_p"], dev)
        if m.any():
            x[m] = x[m] * _uniform(3 * int(m.sum()), *cfg["gains"], dev).view(-1, 3, 1, 1)
    if cfg["bc_p"] > 0:
        m = _pick(n, cfg["bc_p"], dev)
        if m.any():
            k = int(m.sum())
            xb = x[m] * _uniform(k, *cfg["brightness"], dev).view(-1, 1, 1, 1)
            gray = (0.299 * xb[:, 0] + 0.587 * xb[:, 1] + 0.114 * xb[:, 2]).mean((1, 2)).view(-1, 1, 1, 1)
            x[m] = (xb - gray) * _uniform(k, *cfg["contrast"], dev).view(-1, 1, 1, 1) + gray
    if g("shuffle_p") > 0:
        m = _pick(n, cfg["shuffle_p"], dev)
        if m.any():
            perm = torch.argsort(torch.rand(int(m.sum()), 3, device=dev), dim=1)      # one permutation per image
            x[m] = torch.gather(x[m], 1, perm.view(-1, 3, 1, 1).expand(-1, 3, *x.shape[2:]))
    if cfg["blur_p"] > 0:
        m = _pick(n, cfg["blur_p"], dev)
        if m.any():
            x[m] = gaussian_blur(x[m], _uniform(int(m.sum()), *cfg["blur_sigma"], dev))
    if cfg["noise_p"] > 0:
        m = _pick(n, cfg["noise_p"], dev)
        if m.any():
            std = _uniform(int(m.sum()), *cfg["noise_std"], dev).view(-1, 1, 1, 1)
            x[m] = x[m] + torch.randn_like(x[m]) * std
    if g("lines_p") > 0 or g("patch_p") > 0:
        x = draw_artifacts(x, g("lines_p"), g("patch_p"))
    return x.clamp(0, 1)


def class_weights(y_train, power):
    """CE weights (1/frequency)^power, scaled so that the average weight over the training images is 1."""
    freq = np.bincount(y_train, minlength=C.N_CLASSES) / len(y_train)
    w = (1.0 / np.maximum(freq, 1e-8)) ** power
    w = w / (w * freq).sum()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


# ============================================================================ #
# Model, prediction, schedule                                                  #
# ============================================================================ #
def make_model(cfg):
    model = timm.create_model(cfg["model"], pretrained=True, num_classes=C.N_CLASSES,
                              drop_path_rate=cfg["drop_path"], **(cfg.get("model_kwargs") or {})).to(DEVICE)
    if cfg.get("grad_ckpt"):
        model.set_grad_checkpointing(True)
    if cfg.get("model_norm"):
        pc = model.pretrained_cfg
        model._norm = (torch.tensor(pc["mean"], device=DEVICE).view(1, 3, 1, 1),
                       torch.tensor(pc["std"], device=DEVICE).view(1, 3, 1, 1))
    return model


def make_optimizer(model, cfg):
    """AdamW (timm); with cfg["layer_decay"], one parameter group per depth with its lr already scaled.

    timm only stores the layer-decay factor as "lr_scale" and applies it in its own schedulers; our scheduler is a
    torch LambdaLR, which ignores "lr_scale", so the factor is applied to the base lr of every group here.
    """
    opt = timm.optim.create_optimizer_v2(model, "adamw", lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                         layer_decay=cfg.get("layer_decay"))
    for g in opt.param_groups:
        g["lr"] = g["lr"] * g.pop("lr_scale", 1.0)
    return opt


@torch.no_grad()
def predict_proba(model, X, cfg, tta=True, batch_size=None):
    """Class probabilities (N, 10) for uint8 images X; with TTA: mean over the 8 symmetries."""
    batch_size = batch_size or cfg.get("predict_batch", 128)
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        x = normalize(to_float(X[i:i + batch_size], cfg["img_size"], cfg.get("center_crop")), model)
        views = range(8) if tta else [0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            p = sum(F.softmax(model(dihedral(x, k)).float(), dim=1) for k in views) / len(views)
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def make_scheduler(optimizer, cfg, steps_per_epoch):
    """Linear warmup, then cosine decay to ~0, computed per optimisation step."""
    total = cfg["epochs"] * steps_per_epoch
    warm = cfg["warmup_epochs"] * steps_per_epoch
    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def log_progress(cfg, msg):
    """Print msg and append it, with the time, to outputs/<run>/progress.log (if the run folder exists).

    nbconvert --execute shows no cell output until the notebook ends: `tail -f outputs/<run>/progress.log` does.
    """
    print(msg, flush=True)
    f = OUT_DIR / cfg["run_name"] / "progress.log"
    if f.parent.exists():
        with open(f, "a") as fh:
            fh.write(f"{time.strftime('%d/%m %H:%M:%S')}  {msg.strip()}\n")


def _nll(p, y):
    return F.nll_loss(torch.log(torch.tensor(p) + 1e-8), torch.tensor(y)).item()


# ============================================================================ #
# One fold                                                                     #
# ============================================================================ #
def subsample(idx, y, frac, seed):
    """Stratified subset of the images idx: keeps round(frac * n) images of every class (at least 1).

    Nested: with the same seed, the subset for a smaller frac is contained in the subset for a larger one,
    because the random order inside each class does not depend on frac. The global random state is untouched.
    """
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[idx]):
        ic = rng.permutation(idx[y[idx] == c])
        keep.append(ic[:max(1, int(round(frac * len(ic))))])
    return np.sort(np.concatenate(keep))


def flag_weights(cfg, data, k, tr_idx):
    """Per-image training weights for outer fold k from a label-issue file (cfg["label_flags"]).

    Flagged images get weight cfg["flag_weight"] (0 = removed from training); all others 1.
    Validation images are never touched: the flags only concern the training part of fold k.
    """
    w = np.ones(len(tr_idx), np.float32)
    path = cfg.get("label_flags")
    if not path:
        return w
    flags = pd.read_csv(path)
    flags = flags[(flags.outer_fold == k) & flags.flagged.astype(bool)]
    is_flag = data["folds"].id.iloc[tr_idx].isin(set(flags.id)).to_numpy()
    w[is_flag] = cfg.get("flag_weight", 0.0)
    return w


def fit_model(cfg, data, tr_idx, va_idx=None, w_tr=None, tag="", verbose=True):
    """Train one model on the images tr_idx (optional per-image weights w_tr).

    If va_idx is given, both validations (no TTA) are evaluated after every epoch and returned as history.
    """
    X, y = data["X_clean"], data["y"]
    if w_tr is not None:                       # weight 0 = image removed from training
        keep = w_tr > 0
        tr_idx, w_tr = tr_idx[keep], w_tr[keep]
        if np.all(w_tr == 1):
            w_tr = None
    w_of = None if w_tr is None else dict(zip(tr_idx.tolist(), w_tr.tolist()))
    model = make_model(cfg)
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg, math.ceil(len(tr_idx) / cfg["batch_size"]))
    power = cfg.get("class_weight_power", 0.0)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y[tr_idx], power) if power > 0 else None,
                                    label_smoothing=cfg["label_smoothing"],
                                    reduction="none" if w_of else "mean")

    # pseudo-labels (notebook 22): soft targets for every image; the labelled ones get the smoothed one-hot label,
    # the test images the teacher's probabilities. Same number of steps as without pseudo-labels: every batch
    # gets cfg["pseudo_batch"] extra test images, drawn in a random order that restarts when exhausted.
    pl = load_pseudo(cfg, data)
    if pl is not None:
        assert power == 0 and w_of is None, "pseudo-labels: class weights / flags not supported"
        eps = cfg["label_smoothing"]
        X_pl, T_pl = pl
        pl_order, pl_pos = np.random.permutation(len(X_pl)), 0

    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, losses = time.time(), []
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            # augment at the native 256 px (so blur sigma, noise grain, line widths mean the same thing at
            # every input size, and match the test images, which are altered at 256 px), then resize;
            # a centre crop (notebook 21) keeps the native pixel scale, so the same holds after cropping
            x = to_float(X[b], None, cfg.get("center_crop"))
            x = resize(augment(random_dihedral(x), cfg), cfg["img_size"])
            target = torch.as_tensor(y[b], device=DEVICE)
            if pl is not None:
                if pl_pos + cfg["pseudo_batch"] > len(pl_order):
                    pl_order, pl_pos = np.random.permutation(len(X_pl)), 0
                j = np.sort(pl_order[pl_pos:pl_pos + cfg["pseudo_batch"]]); pl_pos += cfg["pseudo_batch"]
                xp = to_float(X_pl[j], None, cfg.get("center_crop"))
                xp = resize(augment(random_dihedral(xp), cfg), cfg["img_size"])
                soft = torch.cat([F.one_hot(target, C.N_CLASSES).float() * (1 - eps) + eps / C.N_CLASSES,
                                  torch.as_tensor(T_pl[j], device=DEVICE, dtype=torch.float32)])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                    logits = model(normalize(torch.cat([x, xp]), model))
                loss = -(soft * F.log_softmax(logits.float(), dim=1)).sum(1).mean()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                    loss = criterion(model(normalize(x, model)), target)
            if w_of:                           # weighted mean over the batch
                wb = torch.tensor([w_of[j] for j in b.tolist()], device=DEVICE, dtype=torch.float32)
                loss = (loss.float() * wb).sum() / wb.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        h = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "seconds": time.time() - t0}
        last = epoch + 1 == cfg["epochs"]
        if va_idx is not None and ((epoch + 1) % cfg.get("eval_every", 1) == 0 or last):
            y_va = y[va_idx]
            p_c = predict_proba(model, data["X_clean"][va_idx], cfg, tta=False)
            p_s = predict_proba(model, data["X_shift"][va_idx], cfg, tta=False)
            h.update({"val_loss_clean": _nll(p_c, y_va), "val_loss_shifted": _nll(p_s, y_va),
                      "f1_clean": C.evaluate(y_va, p_c.argmax(1))["f1_weighted"],
                      "f1_shifted": C.evaluate(y_va, p_s.argmax(1))["f1_weighted"]})
        history.append(h)
        if verbose:
            msg = f"{cfg['run_name']} | {tag} | epoch {h['epoch']:2d} | train loss {h['train_loss']:.3f}"
            if "f1_clean" in h:
                msg += f" | F1 clean {h['f1_clean']:.3f} | F1 shifted {h['f1_shifted']:.3f}"
            log_progress(cfg, msg + f" | {h['seconds']:.0f}s")
    return model, pd.DataFrame(history)


def load_pseudo(cfg, data):
    """(uint8 test images, soft targets) of cfg["pseudo"] (.npz with "ids" and "probs"), or None."""
    if not cfg.get("pseudo") or cfg.get("pseudo_batch", 0) <= 0:
        return None
    z = np.load(cfg["pseudo"], allow_pickle=False)
    pos = pd.Series(np.arange(len(data["test_ids"])), index=pd.Index(data["test_ids"]).astype(str))
    idx = pos.reindex(z["ids"].astype(str)).dropna().astype(int).to_numpy()
    assert len(idx) == len(z["ids"]), "pseudo-label ids not found among the test images"
    probs = z["probs"].astype(np.float32)
    return load_test(data)[idx], probs / probs.sum(1, keepdims=True)


def probe(cfg, data, steps=4):
    """Peak GPU memory (GB) and seconds per training step / per predicted image for cfg (a few real steps).

    Used before a long run to choose the batch / gradient checkpointing and to estimate the duration.
    """
    seed_everything(cfg["seed"])
    if DEVICE == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    tr_idx = np.arange(min(len(data["y"]), cfg["batch_size"] * steps))
    c = {**cfg, "epochs": 1, "warmup_epochs": 1}
    try:
        model, hist = fit_model(c, data, tr_idx, verbose=False)   # epoch time: excludes model download/creation
        sec_step = float(hist.seconds.iloc[0]) / math.ceil(len(tr_idx) / cfg["batch_size"])
        n = min(len(data["y"]), 256)
        predict_proba(model, data["X_clean"][:32], cfg, tta=True)                 # warm-up
        t0 = time.time()
        predict_proba(model, data["X_clean"][:n], cfg, tta=True)
    except torch.OutOfMemoryError:
        model = None
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        return {"oom": True}
    out = {"oom": False, "sec_per_step": sec_step, "sec_per_tta_image": (time.time() - t0) / n,
           "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")}
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return out


def train_fold(cfg, data, k, verbose=True):
    seed_everything(cfg["seed"] + k)
    fold_ids = data["folds"].fold.to_numpy()
    tr_idx, va_idx = np.where(fold_ids != k)[0], np.where(fold_ids == k)[0]
    if cfg.get("train_frac", 1.0) < 1.0:       # learning curve: same validation, fewer training images
        tr_idx = subsample(tr_idx, data["y"], cfg["train_frac"], seed=1000 + k)
        if verbose:
            print(f"{cfg['run_name']} | fold {k}: training on {len(tr_idx)} images ({cfg['train_frac']:.0%})")
    w_tr = flag_weights(cfg, data, k, tr_idx)
    if cfg.get("label_flags") and verbose:
        print(f"{cfg['run_name']} | fold {k}: {int((w_tr != 1).sum())} flagged training images "
              f"(weight {cfg.get('flag_weight', 0.0)}) out of {len(tr_idx)}")
    model, history = fit_model(cfg, data, tr_idx, va_idx, w_tr=w_tr, tag=f"fold {k}", verbose=verbose)
    history.insert(0, "fold", k)
    p_clean = predict_proba(model, data["X_clean"][va_idx], cfg, tta=cfg["tta"])
    p_shift = predict_proba(model, data["X_shift"][va_idx], cfg, tta=cfg["tta"])
    return model, history, va_idx, p_clean, p_shift


def train_fit_check(model, cfg, data, k):
    """F1 of the trained fold-k model on its OWN training images: the "train face" to compare with validation.

    The training loss is not comparable with the validation F1 (augmented images, label smoothing), so a stratified
    subset of cfg["train_check"] training images is predicted exactly like the validation (clean and shifted
    versions, eval mode, no augmentation, same TTA). The training indices are rebuilt as train_fold builds them
    (train_frac subset, images with flag weight 0 removed). Returns {} when the check is off.
    """
    n = cfg.get("train_check", 0)
    if not n:
        return {}
    y = data["y"]
    tr_idx = np.where(data["folds"].fold.to_numpy() != k)[0]
    if cfg.get("train_frac", 1.0) < 1.0:
        tr_idx = subsample(tr_idx, y, cfg["train_frac"], seed=1000 + k)
    tr_idx = tr_idx[flag_weights(cfg, data, k, tr_idx) > 0]
    idx = subsample(tr_idx, y, min(1.0, n / len(tr_idx)), seed=2000 + k)
    out = {}
    for name, X in [("clean", data["X_clean"]), ("shifted", data["X_shift"])]:
        p = predict_proba(model, X[idx], cfg, tta=cfg["tta"])
        out[f"f1_train_{name}"] = C.evaluate(y[idx], p.argmax(1))["f1_weighted"]
        out[f"loss_train_{name}"] = _nll(p, y[idx])
    out["n_train_check"] = len(idx)
    return out


# ============================================================================ #
# Label issues: nested cross-validation inside every outer fold                #
# ============================================================================ #
def find_label_issues(cfg, data, name="label_flags", n_inner=5, max_p_label=0.1, min_p_pred=0.6):
    """Flag likely wrong labels among the TRAINING images of every outer fold, without touching its validation.

    For each outer fold k, its training part is split again into n_inner folds; a model trained on
    n_inner - 1 of them predicts the remaining one (8-view TTA), so every training image of fold k gets
    an out-of-fold probability computed by a model that never saw it nor any image of the validation fold k.
    An image is flagged when the model confidently disagrees with its label:
        p(label) < max_p_label  and  p(predicted class) > min_p_pred.
    Saves outputs/<name>/flags.csv (one row per outer fold and training image). Cached: re-running loads it.
    """
    out = OUT_DIR / name
    f_out = out / "flags.csv"
    if f_out.exists():
        print(f"{name}: already computed, loading {f_out}")
        return pd.read_csv(f_out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "n_inner": n_inner, "max_p_label": max_p_label,
                                                 "min_p_pred": min_p_pred}, indent=2))
    from sklearn.model_selection import StratifiedKFold
    folds, y = data["folds"], data["y"]
    rows, t_start = [], time.time()
    for k in sorted(int(f) for f in folds.fold.unique()):
        tr_idx = np.where(folds.fold.to_numpy() != k)[0]
        probs = np.zeros((len(tr_idx), C.N_CLASSES), np.float32)
        inner = StratifiedKFold(n_inner, shuffle=True, random_state=cfg["seed"] + k)
        for j, (a, b) in enumerate(inner.split(tr_idx, y[tr_idx])):
            t0 = time.time()
            seed_everything(cfg["seed"] + 100 * k + j)
            model, _ = fit_model(cfg, data, tr_idx[a], tag=f"outer {k} inner {j}", verbose=False)
            probs[b] = predict_proba(model, data["X_clean"][tr_idx[b]], cfg, tta=cfg["tta"])
            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            print(f"{name} | outer fold {k} | inner {j}: {len(a)} train / {len(b)} predicted | "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        yk = y[tr_idx]
        p_label = probs[np.arange(len(tr_idx)), yk]
        pred = probs.argmax(1)
        flagged = (p_label < max_p_label) & (probs.max(1) > min_p_pred)
        acc = (pred == yk).mean()
        print(f"{name} | outer fold {k}: inner OOF accuracy {acc:.3f}, flagged {flagged.sum()} / {len(tr_idx)}\n")
        rows.append(pd.DataFrame({"outer_fold": k, "id": folds.id.iloc[tr_idx].to_numpy(), "label": yk,
                                  "pred": pred, "p_label": p_label, "p_pred": probs.max(1), "flagged": flagged}))
    flags = pd.concat(rows, ignore_index=True)
    flags.to_csv(f_out, index=False)
    print(f"{name} done in {(time.time() - t_start) / 60:.1f} min")
    return flags


# ============================================================================ #
# One experiment (all folds)                                                   #
# ============================================================================ #
def run_dir(cfg):
    return OUT_DIR / cfg["run_name"]


def run_experiment(cfg, data, force=False):
    """Train all folds of cfg, save OOF + test predictions + submission, append to the log.

    If the experiment was already completed (results.json exists) it is not re-run, unless force=True.
    Returns the summary dict (also saved as results.json).
    """
    out = run_dir(cfg)
    if (out / "results.json").exists() and not force:
        print(f"{cfg['run_name']}: already done, loading results")
        return json.loads((out / "results.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    folds, y = data["folds"], data["y"]
    oof_c = np.zeros((len(folds), C.N_CLASSES), np.float32)
    oof_s = np.zeros((len(folds), C.N_CLASSES), np.float32)
    X_test = load_test(data)
    test_probs, histories, fold_rows = [], [], []
    t_start = time.time()

    for k in cfg["folds"]:
        t0 = time.time()
        log_progress(cfg, f"{cfg['run_name']} | fold {k}: start")
        model, hist, va_idx, p_c, p_s = train_fold(cfg, data, k)
        oof_c[va_idx], oof_s[va_idx] = p_c, p_s
        r_c, r_s = C.evaluate(y[va_idx], p_c.argmax(1)), C.evaluate(y[va_idx], p_s.argmax(1))
        fit = train_fit_check(model, cfg, data, k)
        fold_rows.append({"fold": k, **C.summary_row(cfg["run_name"], r_c, r_s), **fit,
                          "minutes": (time.time() - t0) / 60})
        histories.append(hist)
        t1 = time.time()
        test_probs.append(predict_proba(model, X_test, cfg, tta=cfg["tta"]))
        log_progress(cfg, f"{cfg['run_name']} | fold {k}: test predictions ({len(X_test)} images, TTA {cfg['tta']}) "
                 f"in {(time.time() - t1) / 60:.1f} min")
        if cfg["save_models"]:
            torch.save(model.state_dict(), out / f"model_fold{k}.pt")
        log_progress(cfg, f"{cfg['run_name']} | fold {k} with TTA: F1 clean {r_c['f1_weighted']:.4f} | "
              f"F1 shifted {r_s['f1_weighted']:.4f} | {(time.time() - t0) / 60:.1f} min")
        if fit:
            log_progress(cfg, f"{cfg['run_name']} | fold {k} fit check ({fit['n_train_check']} training images, same TTA): "
                  f"train F1 clean {fit['f1_train_clean']:.4f} (gap {fit['f1_train_clean'] - r_c['f1_weighted']:+.4f}) | "
                  f"shifted {fit['f1_train_shifted']:.4f} (gap {fit['f1_train_shifted'] - r_s['f1_weighted']:+.4f})")
        print()
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # --- out-of-fold predictions (same format as the baseline) ---
    oof = pd.DataFrame({"id": folds.id, "label": y, "fold": folds.fold})
    for name, P in [("clean", oof_c), ("shifted", oof_s)]:
        for c in range(C.N_CLASSES):
            oof[f"p{c}_{name}"] = P[:, c]
    oof.to_csv(out / "oof.csv", index=False)
    pd.concat(histories).to_csv(out / "history.csv", index=False)

    # --- test: mean over the fold models ---
    test_probs = np.stack(test_probs)
    np.save(out / "test_probs.npy", test_probs)
    sub = pd.DataFrame({"id": data["test_ids"], "label": test_probs.mean(0).argmax(1)})
    sub.to_csv(out / ("submission_SMOKE_TEST.csv" if data["smoke_test"] else "submission.csv"), index=False)

    # --- summary + log ---
    done = folds.fold.isin(cfg["folds"]).to_numpy()
    res_c, res_s = C.evaluate(y[done], oof_c[done].argmax(1)), C.evaluate(y[done], oof_s[done].argmax(1))
    fr = pd.DataFrame(fold_rows)
    results = {"run_name": cfg["run_name"], "note": cfg["note"],
               "oof_f1_clean": res_c["f1_weighted"], "oof_f1_shifted": res_s["f1_weighted"],
               "cv_f1_clean_mean": fr.f1_clean.mean(), "cv_f1_clean_std": fr.f1_clean.std(),
               "cv_f1_shifted_mean": fr.f1_shifted.mean(), "cv_f1_shifted_std": fr.f1_shifted.std(),
               **({"train_f1_clean_mean": fr.f1_train_clean.mean(), "train_f1_shifted_mean": fr.f1_train_shifted.mean(),
                   "fit_gap_clean": (fr.f1_train_clean - fr.f1_clean).mean(),
                   "fit_gap_shifted": (fr.f1_train_shifted - fr.f1_shifted).mean()}
                  if "f1_train_clean" in fr else {}),
               "f1_per_class_clean": res_c["f1_per_class"].round(4).to_dict(),
               "f1_per_class_shifted": res_s["f1_per_class"].round(4).to_dict(),
               "minutes": (time.time() - t_start) / 60}
    (out / "results.json").write_text(json.dumps(results, indent=2))

    if not data["smoke_test"]:
        now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
        rows = [{"date": now, "train_set": "clean (keep=True)", "kaggle": None, "note": cfg["note"], **r} for r in fold_rows]
        rows.append({"date": now, "fold": "OOF", "train_set": "clean (keep=True)",
                     **C.summary_row(cfg["run_name"], res_c, res_s), "kaggle": None, "note": cfg["note"]})
        log = pd.concat([pd.read_csv(LOG_FILE), pd.DataFrame(rows)]) if LOG_FILE.exists() else pd.DataFrame(rows)
        log.to_csv(LOG_FILE, index=False)

    log_progress(cfg, f"{cfg['run_name']} done in {results['minutes']:.1f} min: OOF F1 clean {res_c['f1_weighted']:.4f} | "
          f"shifted {res_s['f1_weighted']:.4f}")
    return results


# ============================================================================ #
# Comparison of experiments                                                    #
# ============================================================================ #
def oof_scores(run_name):
    """Weighted and per-class F1 recomputed from outputs/<run_name>/oof.csv (works for the baseline too)."""
    oof = pd.read_csv(OUT_DIR / run_name / "oof.csv")
    y = oof.label.to_numpy()
    out = {}
    for name in ["clean", "shifted"]:
        P = oof[[f"p{c}_{name}" for c in range(C.N_CLASSES)]].to_numpy()
        out[name] = C.evaluate(y, P.argmax(1))
    return out


def compare(run_names, reference="baseline_convnext_tiny_256"):
    """Table of OOF F1 (clean / shifted / class 4) for several runs, with the difference from the reference."""
    ref = oof_scores(reference)
    rows = []
    for name in [reference] + [r for r in run_names if r != reference]:
        if not (OUT_DIR / name / "oof.csv").exists():
            continue
        s = oof_scores(name)
        rows.append({"run": name,
                     "F1 clean": s["clean"]["f1_weighted"], "F1 shifted": s["shifted"]["f1_weighted"],
                     "Δ clean": s["clean"]["f1_weighted"] - ref["clean"]["f1_weighted"],
                     "Δ shifted": s["shifted"]["f1_weighted"] - ref["shifted"]["f1_weighted"],
                     "gap (clean − shifted)": s["clean"]["f1_weighted"] - s["shifted"]["f1_weighted"],
                     "cigar clean": s["clean"]["f1_per_class"].iloc[4],
                     "cigar shifted": s["shifted"]["f1_per_class"].iloc[4]})
    return pd.DataFrame(rows).set_index("run")


def per_class(run_names, which="shifted"):
    """Per-class OOF F1 of several runs side by side (validation 'clean' or 'shifted')."""
    return pd.DataFrame({name: oof_scores(name)[which]["f1_per_class"] for name in run_names
                         if (OUT_DIR / name / "oof.csv").exists()})
