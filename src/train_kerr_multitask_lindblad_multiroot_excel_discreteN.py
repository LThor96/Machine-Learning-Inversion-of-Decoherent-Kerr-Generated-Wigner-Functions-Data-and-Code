#!/usr/bin/env python3
r"""
Multi root training for FULL LINDBLAD Kerr dataset(s), with separable decoherence
+ Excel CSV logging of losses per epoch AND per N (especially for N > train_n_max).

UPDATED (Discrete N aware version):
- N is physically DISCRETE (integer photon number).
- We still regress sqrt(N) to allow extrapolation beyond training N range,
  BUT we also:
    (1) report N as discrete via rounding,
    (2) log rounded N MAE and exact rounded N accuracy,
    (3) add a differentiable soft integer likeness regulariser that gently
        encourages N_pred to lie near integer values (without breaking extrapolation).

Decoherence is recorded properly as separable Lindblad channels:
- amplitude damping (loss): kappa
- pure dephasing: gamma_phi
- optional mode classification: loss dephase both

NORMALISATION (important for decoherence learning):
- Do NOT per image min max normalise W; it destroys negativity magnitude.
- We use the theoretical single mode Wigner bound: |W| <= 2 pi
  clamp to [-2 pi, +2 pi], then map to [0,1].

NEW FEATURE:
- train_n_max sweep support
  Use --train_n_max_list "5,10,15" to run multiple experiments in one call.
  Each run writes to out_dir/run_trainNmax_XX
"""

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    class tqdm:
        def __init__(self, it=None, total=None, desc=None): self.it = it
        def __iter__(self): return iter(self.it)
        def update(self, *a, **k): pass
        def close(self): pass


W_MAX = 2.0 / math.pi  # theoretical single mode Wigner magnitude bound


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------
def infer_mode_label(kappa: float, gamma_phi: float, eps: float = 1e-8) -> int:
    """0=loss, 1=dephase, 2=both"""
    k = float(kappa)
    g = float(gamma_phi)
    has_k = k > eps
    has_g = g > eps
    if has_k and (not has_g):
        return 0
    if (not has_k) and has_g:
        return 1
    if has_k and has_g:
        return 2
    return 2


def angular_error_from_cos_sin(cos_pred, sin_pred, cos_tgt, sin_tgt):
    """Absolute wrapped angle error in radians, per sample."""
    ang_pred = torch.atan2(sin_pred, cos_pred)
    ang_tgt = torch.atan2(sin_tgt, cos_tgt)
    d = ang_pred - ang_tgt
    d = torch.atan2(torch.sin(d), torch.cos(d))
    return torch.abs(d)


def discrete_N_metrics_from_sqrtN(pred_sqrtN: torch.Tensor, true_sqrtN: torch.Tensor):
    """
    pred_sqrtN, true_sqrtN: [B]
    Returns:
      N_pred_float: [B] float
      N_pred_round: [B] int64
      N_true_int:   [B] int64
      round_mae: scalar float tensor
      round_acc: scalar float tensor
    """
    N_pred = pred_sqrtN ** 2
    N_true = true_sqrtN ** 2

    N_round = torch.round(N_pred).to(torch.int64)
    N_true_i = torch.round(N_true).to(torch.int64)

    mae = torch.abs(N_round.to(torch.float32) - N_true_i.to(torch.float32)).mean()
    acc = (N_round == N_true_i).to(torch.float32).mean()
    return N_pred, N_round, N_true_i, mae, acc


def soft_integer_penalty(N_pred: torch.Tensor, n_min: int, n_max: int, tau: float = 0.25):
    """
    Differentiable distance to nearest integer penalty on N_pred using a softmin.

    penalty ~= min_k (N_pred - k)^2 but differentiable
    N_pred: [B]
    """
    k = torch.arange(n_min, n_max + 1, device=N_pred.device, dtype=N_pred.dtype)  # [K]
    d2 = (N_pred[:, None] - k[None, :]) ** 2  # [B,K]
    w = torch.softmax(-d2 / max(float(tau), 1e-6), dim=1)
    softmin = (w * d2).sum(dim=1)  # [B]
    return softmin


def decoh_magnitude(kappa: torch.Tensor, gamma_phi: torch.Tensor) -> torch.Tensor:
    """decoh := sqrt(kappa^2 + gamma_phi^2)"""
    return torch.sqrt(kappa * kappa + gamma_phi * gamma_phi + 1e-12)


def _pfloat_to_float(s: str) -> float:
    """
    Convert strings like "6p28237463" or "0p18542466" to float.
    """
    if "p" not in s:
        return float(s)
    return float(s.replace("p", ".", 1))


# Matches:
# N50_chi6p28237463_k0p18542466_g0p19649600_i0003050.npz
_FILENAME_RE = re.compile(
    r"^N(?P<N>\d+)_chi(?P<chi>\d+p\d+)_k(?P<k>\d+p\d+)_g(?P<g>\d+p\d+)_i(?P<i>\d+)\.npz$"
)


def parse_params_from_filename(name: str):
    """
    Returns (N, chi, kappa, gamma_phi) floats from a filename.
    Raises ValueError if parse fails.
    """
    m = _FILENAME_RE.match(name)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {name}")
    N = float(int(m.group("N")))
    chi = _pfloat_to_float(m.group("chi"))
    kappa = _pfloat_to_float(m.group("k"))
    gamma_phi = _pfloat_to_float(m.group("g"))
    return N, chi, kappa, gamma_phi


def find_sample_npz_files(root: Path):
    """
    Find sample npz files under root.
    Accepts either:
      root is the samples directory itself
      root contains a 'samples' directory
    Excludes *.polar.npz
    """
    root = Path(root)

    candidates = []
    if root.is_dir():
        candidates.append(root)
        if (root / "samples").is_dir():
            candidates.append(root / "samples")

    found = []
    for d in candidates:
        for p in d.glob("*.npz"):
            if p.name.endswith(".polar.npz"):
                continue
            found.append(p)

    seen = set()
    out = []
    for p in found:
        sp = str(p.resolve())
        if sp not in seen:
            seen.add(sp)
            out.append(p)
    return out


def parse_int_list(s: str):
    """
    Parse comma separated integers like "5,10,15"
    """
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out = []
    for p in parts:
        try:
            out.append(int(p))
        except Exception as e:
            raise ValueError(f"Bad integer in train_n_max_list: {p}") from e
    if len(out) == 0:
        return None
    return out


# -------------------------------------------------------------------------
# Dataset (multi root)
# -------------------------------------------------------------------------
class KerrMultiRootDataset(Dataset):
    """
    Loads and concatenates multiple dataset roots.

    This version supports two ingestion modes per root:
      1) CSV mode, if root/csv_name exists and contains the expected columns.
      2) Filename mode, otherwise scan for *.npz samples and parse N, chi, kappa, gamma_phi from filename.

    Each row stores an absolute file path.
    """
    def __init__(
        self,
        data_dirs: list[str],
        csv_name: str = "dataset.csv",
        use_polar_sidecar: bool = False,
        sidecar_suffix: str = ".polar.npz",
        include_mode_label: bool = False,
    ):
        super().__init__()
        self.use_polar_sidecar = use_polar_sidecar
        self.sidecar_suffix = sidecar_suffix
        self.include_mode_label = include_mode_label

        rows = []
        parse_failures = 0
        total_scanned = 0

        for d in data_dirs:
            root = Path(d)
            if not root.exists():
                raise FileNotFoundError(f"Data dir not found: {root}")

            csv_path = root / csv_name

            if csv_path.exists():
                df = pd.read_csv(csv_path)

                required = {"file", "chi", "n_photons", "kappa", "gamma_phi"}
                if not required.issubset(df.columns):
                    raise ValueError(f"CSV {csv_path} must contain columns {required}")

                abs_files = [(root / f).as_posix() for f in df["file"].astype(str).tolist()]
                for i in range(len(df)):
                    rows.append({
                        "abs_file": abs_files[i],
                        "chi": float(df.loc[i, "chi"]),
                        "N": float(df.loc[i, "n_photons"]),
                        "kappa": float(df.loc[i, "kappa"]),
                        "gamma_phi": float(df.loc[i, "gamma_phi"]),
                        "root": str(root),
                    })
            else:
                sample_files = find_sample_npz_files(root)
                total_scanned += len(sample_files)
                if len(sample_files) == 0:
                    raise ValueError(f"No .npz samples found under: {root}")

                for p in sample_files:
                    try:
                        N, chi, kappa, gamma_phi = parse_params_from_filename(p.name)
                    except Exception:
                        parse_failures += 1
                        continue

                    rows.append({
                        "abs_file": p.as_posix(),
                        "chi": float(chi),
                        "N": float(N),
                        "kappa": float(kappa),
                        "gamma_phi": float(gamma_phi),
                        "root": str(root),
                    })

        if len(rows) == 0:
            raise ValueError(
                "No rows loaded. If using filename mode, check that filenames match "
                "N{int}_chi{a}p{b}_k{c}p{d}_g{e}p{f}_i{digits}.npz"
            )

        if parse_failures > 0:
            raise ValueError(
                f"Filename parsing failed for {parse_failures} files out of {total_scanned} scanned in filename mode. "
                "Fix the naming or adjust the regex."
            )

        self.df = pd.DataFrame(rows)

        with np.load(self.df.loc[0, "abs_file"], mmap_mode="r") as d0:
            W0 = d0["W"]
        if W0.ndim != 2 or W0.shape[0] != W0.shape[1]:
            raise ValueError(f"First W must be square 2D, got {W0.shape}")
        self.HW = int(W0.shape[0])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        npz_path = Path(row["abs_file"])

        with np.load(npz_path, mmap_mode="r") as d:
            W = d["W"].astype(np.float32, copy=False)

        Wc = np.clip(W, -W_MAX, W_MAX)
        Wn = (Wc / W_MAX + 1.0) * 0.5
        WP = torch.from_numpy(Wn[None, ...])  # [1,H,W]

        N_true = float(row["N"])
        N_int = int(round(N_true))
        chi = float(row["chi"]) % (2.0 * math.pi)

        kappa_true = max(0.0, float(row["kappa"]))
        gamma_true = max(0.0, float(row["gamma_phi"]))

        y = {
            "chi_cos": torch.tensor(math.cos(chi), dtype=torch.float32),
            "chi_sin": torch.tensor(math.sin(chi), dtype=torch.float32),
            "sqrtN": torch.tensor(math.sqrt(max(0.0, N_true)), dtype=torch.float32),
            "N_int": torch.tensor(N_int, dtype=torch.long),
            "kappa": torch.tensor(kappa_true, dtype=torch.float32),
            "gamma_phi": torch.tensor(gamma_true, dtype=torch.float32),
        }

        if self.include_mode_label:
            y["mode_label"] = torch.tensor(
                infer_mode_label(kappa_true, gamma_true),
                dtype=torch.long
            )

        aux = {"npz_path": str(npz_path), "root": str(row["root"])}

        if self.use_polar_sidecar:
            sidecar = npz_path.with_suffix(self.sidecar_suffix)
            if sidecar.exists():
                with np.load(sidecar, mmap_mode="r") as sd:
                    if "Wpolar" not in sd.files:
                        raise KeyError(f"Polar sidecar missing key 'Wpolar': {sidecar} has {sd.files}")
                    Wpolar = sd["Wpolar"].astype(np.float32, copy=False)
                aux["Wpolar"] = torch.from_numpy(Wpolar[None, ...])  # [1,Nr,Nt]
                aux["has_polar"] = torch.tensor(1, dtype=torch.long)
            else:
                raise FileNotFoundError(f"Polar sidecar missing: {sidecar}")

        return WP, y, aux


def pack_targets(batch_y, device: torch.device):
    """
    Supports both default collated dict[str, Tensor] and list[dict].
    """
    if isinstance(batch_y, dict):
        out = {}
        for k, v in batch_y.items():
            if torch.is_tensor(v):
                out[k] = v.to(device=device)
            else:
                out[k] = torch.as_tensor(v, device=device)
        return out

    if isinstance(batch_y, (list, tuple)) and len(batch_y) > 0 and isinstance(batch_y[0], dict):
        out = {}
        for k in batch_y[0].keys():
            vals = [y[k] for y in batch_y]
            if torch.is_tensor(vals[0]):
                out[k] = torch.stack(vals, dim=0).to(device=device)
            else:
                out[k] = torch.as_tensor(vals, device=device)
        return out

    raise TypeError(f"Unsupported batch_y type for pack_targets: {type(batch_y)}")


def pack_aux(batch_aux, device: torch.device):
    """
    Default collate yields dict[str, Tensor or list], but if something odd happens, normalize it.
    """
    if isinstance(batch_aux, dict):
        out = {}
        for k, v in batch_aux.items():
            if torch.is_tensor(v):
                out[k] = v.to(device=device)
            else:
                out[k] = v
        return out
    return batch_aux


# -------------------------------------------------------------------------
# Model
# -------------------------------------------------------------------------
class InverseKerrLindbladAE(nn.Module):
    """
    Autoencoder plus regression head (plus optional decoherence mode classifier).
    """
    def __init__(self, base_channels: int = 32, predict_mode: bool = False):
        super().__init__()
        self.predict_mode = bool(predict_mode)

        self.enc = nn.Sequential(
            nn.Conv2d(1, base_channels, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.dec = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc_reg = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_channels * 8, base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Linear(base_channels * 4, 5),  # [chi_cos, chi_sin, sqrtN, kappa, gamma_phi]
        )

        if self.predict_mode:
            self.fc_mode = nn.Sequential(
                nn.Flatten(),
                nn.Linear(base_channels * 8, base_channels * 4),
                nn.ReLU(inplace=True),
                nn.Linear(base_channels * 4, 3),  # loss dephase both
            )

        self.softplus = nn.Softplus(beta=1.0)

    def forward(self, x):
        z = self.enc(x)
        rec = self.dec(z)
        pooled = self.pool(z)

        raw = self.fc_reg(pooled)

        chi_cs = torch.tanh(raw[:, 0:2])         # [-1,1]
        sqrtN = self.softplus(raw[:, 2:3])       # >=0
        kappa = self.softplus(raw[:, 3:4])       # >=0
        gamma = self.softplus(raw[:, 4:5])       # >=0

        out = {
            "chi_cos": chi_cs[:, 0],
            "chi_sin": chi_cs[:, 1],
            "sqrtN": sqrtN[:, 0],
            "kappa": kappa[:, 0],
            "gamma_phi": gamma[:, 0],
        }

        if self.predict_mode:
            out["mode_logits"] = self.fc_mode(pooled)

        return rec, out


# -------------------------------------------------------------------------
# Polar loss (optional)
# -------------------------------------------------------------------------
def make_polar_grid(HW: int, Nr: int, Nt: int, device: torch.device):
    H = W = HW
    r = torch.linspace(0, 1, steps=Nr, device=device)
    t = torch.linspace(-math.pi, math.pi, steps=Nt, device=device)
    R, T = torch.meshgrid(r, t, indexing="ij")
    maxR = 0.95 * (min(H, W) / 2.0)
    X = maxR * R * torch.cos(T) + (W - 1) / 2.0
    Y = maxR * R * torch.sin(T) + (H - 1) / 2.0
    Xn = (X / ((W - 1) / 2.0)) - 1.0
    Yn = (Y / ((H - 1) / 2.0)) - 1.0
    return torch.stack([Xn, Yn], dim=-1)  # [Nr,Nt,2]


def to_polar(img: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    g = grid.unsqueeze(0).repeat(img.size(0), 1, 1, 1)
    return F.grid_sample(img, g, mode="bilinear", align_corners=True)


# -------------------------------------------------------------------------
# Loss components
# -------------------------------------------------------------------------
def compute_param_components(pred: dict, tgt: dict, w_unit: float):
    """
    Per sample squared errors for regression targets.
    Returns per sample loss components:
      l_chi_i, l_N_i, l_k_i, l_g_i, l_unit_i, l_param_i
    """
    l_chi = (pred["chi_cos"] - tgt["chi_cos"]) ** 2 + (pred["chi_sin"] - tgt["chi_sin"]) ** 2
    l_N = (pred["sqrtN"] - tgt["sqrtN"]) ** 2
    l_k = (pred["kappa"] - tgt["kappa"]) ** 2
    l_g = (pred["gamma_phi"] - tgt["gamma_phi"]) ** 2
    norm2 = pred["chi_cos"] ** 2 + pred["chi_sin"] ** 2
    l_unit = (norm2 - 1.0) ** 2
    l_param = l_chi + l_N + l_k + l_g + float(w_unit) * l_unit
    return l_chi, l_N, l_k, l_g, l_unit, l_param


# -------------------------------------------------------------------------
# Train eval plus by N breakdown
# -------------------------------------------------------------------------
def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    polar_grid,
    w_img,
    w_param,
    w_polar,
    w_unit,
    w_mode,
    w_N_disc,
    N_disc_min,
    N_disc_max,
    N_disc_tau,
):
    model.train()
    tot_loss = 0.0
    tot_ang = 0.0
    tot_N_mae = 0.0
    tot_N_acc = 0.0
    n = 0

    pbar = tqdm(loader, total=len(loader), desc="train")
    for WP, y, aux in pbar:
        WP = WP.to(device=device, dtype=torch.float32)
        y = pack_targets(y, device)
        aux = pack_aux(aux, device)

        optimizer.zero_grad(set_to_none=True)
        rec, pred = model(WP)

        l_img_i = ((rec - WP) ** 2).mean(dim=(1, 2, 3))

        l_chi_i, l_N_i, l_k_i, l_g_i, l_unit_i, l_param_i = compute_param_components(pred, y, w_unit)

        if w_N_disc > 0.0:
            N_pred = pred["sqrtN"] ** 2
            l_Ndisc_i = soft_integer_penalty(N_pred, int(N_disc_min), int(N_disc_max), float(N_disc_tau))
        else:
            l_Ndisc_i = torch.zeros_like(l_img_i)

        if (polar_grid is not None) and ("Wpolar" in aux):
            has_polar = aux.get("has_polar", None)
            tgt_polar = aux["Wpolar"].to(device=device, dtype=rec.dtype)
            rec_polar = to_polar(rec, polar_grid)
            l_polar_raw = ((rec_polar - tgt_polar) ** 2).mean(dim=(1, 2, 3))
            if has_polar is not None:
                hp = has_polar.to(device=device).to(rec.dtype).view(-1)
                l_polar_i = l_polar_raw * hp
            else:
                l_polar_i = l_polar_raw
        else:
            l_polar_i = torch.zeros_like(l_img_i)

        if ("mode_label" in y) and ("mode_logits" in pred):
            l_mode_i = F.cross_entropy(pred["mode_logits"], y["mode_label"], reduction="none")
        else:
            l_mode_i = torch.zeros_like(l_img_i)

        loss_i = (
            w_img * l_img_i
            + w_param * l_param_i
            + w_polar * l_polar_i
            + w_mode * l_mode_i
            + w_N_disc * l_Ndisc_i
        )
        loss = loss_i.mean()

        loss.backward()
        optimizer.step()

        B = WP.size(0)
        n += B

        ang_i = angular_error_from_cos_sin(pred["chi_cos"], pred["chi_sin"], y["chi_cos"], y["chi_sin"])
        tot_loss += loss.item() * B
        tot_ang += ang_i.mean().item() * B

        _, _, _, N_mae, N_acc = discrete_N_metrics_from_sqrtN(pred["sqrtN"], y["sqrtN"])
        tot_N_mae += float(N_mae.item()) * B
        tot_N_acc += float(N_acc.item()) * B

        pbar.set_postfix({
            "loss": tot_loss / n,
            "angMAE(rad)": tot_ang / n,
            "Nacc": tot_N_acc / n,
        })

    return {
        "loss": tot_loss / max(1, n),
        "ang_mae_rad": tot_ang / max(1, n),
        "N_round_mae": tot_N_mae / max(1, n),
        "N_round_acc": tot_N_acc / max(1, n),
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    polar_grid,
    w_img,
    w_param,
    w_polar,
    w_unit,
    w_mode,
    w_N_disc,
    N_disc_min,
    N_disc_max,
    N_disc_tau,
    train_n_max: int | None = None,
):
    model.eval()

    tot_loss = 0.0
    tot_ang = 0.0
    tot_N_mae = 0.0
    tot_N_acc = 0.0
    tot_mode_acc = 0.0
    n_total = 0

    byN = {}

    def ensure(Ni):
        if Ni not in byN:
            byN[Ni] = {
                "count": 0,
                "loss_sum": 0.0,
                "img_sum": 0.0,
                "param_sum": 0.0,
                "polar_sum": 0.0,
                "mode_sum": 0.0,
                "mode_acc_sum": 0.0,
                "ang_sum": 0.0,
                "mse_sqrtN_sum": 0.0,
                "mse_kappa_sum": 0.0,
                "mse_gamma_sum": 0.0,
                "mse_decohmag_sum": 0.0,
                "N_round_mae_sum": 0.0,
                "N_round_acc_sum": 0.0,
            }

    pbar = tqdm(loader, total=len(loader), desc="val")
    for WP, y, aux in pbar:
        WP = WP.to(device=device, dtype=torch.float32)
        y = pack_targets(y, device)
        aux = pack_aux(aux, device)

        rec, pred = model(WP)

        l_img_i = ((rec - WP) ** 2).mean(dim=(1, 2, 3))

        l_chi_i, l_N_i, l_k_i, l_g_i, l_unit_i, l_param_i = compute_param_components(pred, y, w_unit)

        if w_N_disc > 0.0:
            N_pred_float = pred["sqrtN"] ** 2
            l_Ndisc_i = soft_integer_penalty(N_pred_float, int(N_disc_min), int(N_disc_max), float(N_disc_tau))
        else:
            l_Ndisc_i = torch.zeros_like(l_img_i)

        if (polar_grid is not None) and ("Wpolar" in aux):
            has_polar = aux.get("has_polar", None)
            tgt_polar = aux["Wpolar"].to(device=device, dtype=rec.dtype)
            rec_polar = to_polar(rec, polar_grid)
            l_polar_raw = ((rec_polar - tgt_polar) ** 2).mean(dim=(1, 2, 3))
            if has_polar is not None:
                hp = has_polar.to(device=device).to(rec.dtype).view(-1)
                l_polar_i = l_polar_raw * hp
            else:
                l_polar_i = l_polar_raw
        else:
            l_polar_i = torch.zeros_like(l_img_i)

        if ("mode_label" in y) and ("mode_logits" in pred):
            l_mode_i = F.cross_entropy(pred["mode_logits"], y["mode_label"], reduction="none")
            mode_pred = torch.argmax(pred["mode_logits"], dim=1)
            mode_acc_i = (mode_pred == y["mode_label"]).to(torch.float32)
        else:
            l_mode_i = torch.zeros_like(l_img_i)
            mode_acc_i = torch.zeros_like(l_img_i)

        loss_i = (
            w_img * l_img_i
            + w_param * l_param_i
            + w_polar * l_polar_i
            + w_mode * l_mode_i
            + w_N_disc * l_Ndisc_i
        )

        ang_i = angular_error_from_cos_sin(pred["chi_cos"], pred["chi_sin"], y["chi_cos"], y["chi_sin"])

        N_pred, N_round, N_true_i, N_mae, N_acc = discrete_N_metrics_from_sqrtN(pred["sqrtN"], y["sqrtN"])

        decoh_true = decoh_magnitude(y["kappa"], y["gamma_phi"])
        decoh_pred = decoh_magnitude(pred["kappa"], pred["gamma_phi"])
        mse_decohmag_i = (decoh_pred - decoh_true) ** 2

        B = WP.size(0)
        n_total += B
        tot_loss += loss_i.mean().item() * B
        tot_ang += ang_i.mean().item() * B
        tot_N_mae += float(N_mae.item()) * B
        tot_N_acc += float(N_acc.item()) * B
        tot_mode_acc += float(mode_acc_i.mean().item()) * B

        N_int = y["N_int"].to(torch.int64).detach().cpu().numpy()

        loss_np = loss_i.detach().cpu().numpy()
        img_np = l_img_i.detach().cpu().numpy()
        param_np = l_param_i.detach().cpu().numpy()
        polar_np = l_polar_i.detach().cpu().numpy()
        mode_np = l_mode_i.detach().cpu().numpy()
        modeacc_np = mode_acc_i.detach().cpu().numpy()
        ang_np = ang_i.detach().cpu().numpy()

        mse_sqrtN_np = l_N_i.detach().cpu().numpy()
        mse_kappa_np = l_k_i.detach().cpu().numpy()
        mse_gamma_np = l_g_i.detach().cpu().numpy()
        mse_decohmag_np = mse_decohmag_i.detach().cpu().numpy()

        N_round_np = N_round.detach().cpu().numpy()
        N_true_np = N_true_i.detach().cpu().numpy()

        for i in range(B):
            Ni = int(N_int[i])
            ensure(Ni)
            byN[Ni]["count"] += 1
            byN[Ni]["loss_sum"] += float(loss_np[i])
            byN[Ni]["img_sum"] += float(img_np[i])
            byN[Ni]["param_sum"] += float(param_np[i])
            byN[Ni]["polar_sum"] += float(polar_np[i])
            byN[Ni]["mode_sum"] += float(mode_np[i])
            byN[Ni]["mode_acc_sum"] += float(modeacc_np[i])
            byN[Ni]["ang_sum"] += float(ang_np[i])

            byN[Ni]["mse_sqrtN_sum"] += float(mse_sqrtN_np[i])
            byN[Ni]["mse_kappa_sum"] += float(mse_kappa_np[i])
            byN[Ni]["mse_gamma_sum"] += float(mse_gamma_np[i])
            byN[Ni]["mse_decohmag_sum"] += float(mse_decohmag_np[i])

            byN[Ni]["N_round_mae_sum"] += float(abs(float(N_round_np[i]) - float(N_true_np[i])))
            byN[Ni]["N_round_acc_sum"] += float(1.0 if int(N_round_np[i]) == int(N_true_np[i]) else 0.0)

        pbar.set_postfix({"loss": tot_loss / n_total, "angMAE(rad)": tot_ang / n_total})

    overall = {
        "loss": tot_loss / max(1, n_total),
        "ang_mae_rad": tot_ang / max(1, n_total),
        "N_round_mae": tot_N_mae / max(1, n_total),
        "N_round_acc": tot_N_acc / max(1, n_total),
    }
    if n_total > 0:
        overall["mode_acc"] = tot_mode_acc / max(1, n_total)

    rows = []
    for Ni in sorted(byN.keys()):
        c = byN[Ni]["count"]
        rows.append({
            "N": Ni,
            "count": c,
            "is_extrap": (train_n_max is not None and Ni > int(train_n_max)),
            "loss_mean": byN[Ni]["loss_sum"] / c,
            "img_mse_mean": byN[Ni]["img_sum"] / c,
            "param_mse_mean": byN[Ni]["param_sum"] / c,
            "polar_mse_mean": byN[Ni]["polar_sum"] / c,
            "mode_ce_mean": byN[Ni]["mode_sum"] / c,
            "mode_acc": byN[Ni]["mode_acc_sum"] / c,
            "chi_ang_mae_rad": byN[Ni]["ang_sum"] / c,
            "N_round_mae": byN[Ni]["N_round_mae_sum"] / c,
            "N_round_acc": byN[Ni]["N_round_acc_sum"] / c,
            "mse_sqrtN": byN[Ni]["mse_sqrtN_sum"] / c,
            "mse_kappa": byN[Ni]["mse_kappa_sum"] / c,
            "mse_gamma_phi": byN[Ni]["mse_gamma_sum"] / c,
            "mse_decoh_magnitude": byN[Ni]["mse_decohmag_sum"] / c,
        })
    byN_df = pd.DataFrame(rows)

    return overall, byN_df


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------
def run_training_once(args, ds, dev, out_dir_run: Path, train_n_max_value: int | None):
    """
    One complete training run for a specific train_n_max_value.
    Writes checkpoints and logs into out_dir_run.
    """
    out_dir_run.mkdir(parents=True, exist_ok=True)

    # determinism per run so comparisons are fair
    torch.manual_seed(123)
    np.random.seed(123)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(123)

    # split
    if train_n_max_value is not None:
        Nvals = ds.df["N"].astype(float).to_numpy()
        train_idxs = np.where(Nvals <= float(train_n_max_value))[0]
        val_idxs = np.where(Nvals > float(train_n_max_value))[0]
        if len(train_idxs) == 0 or len(val_idxs) == 0:
            raise ValueError("train_n_max split produced empty train or val. Check N range.")
        rng = np.random.default_rng(123)
        rng.shuffle(train_idxs)
        rng.shuffle(val_idxs)
        print(f"[split] extrapolation: train N<= {train_n_max_value} ({len(train_idxs)}), val N> {train_n_max_value} ({len(val_idxs)})")
    else:
        idxs = np.arange(len(ds))
        rng = np.random.default_rng(123)
        rng.shuffle(idxs)
        n_val = max(1, int(args.val_frac * len(ds))) if len(ds) > 1 else 0
        val_idxs = idxs[:n_val]
        train_idxs = idxs[n_val:]
        print(f"[split] random: train={len(train_idxs)} val={len(val_idxs)} total={len(ds)}")

    from torch.utils.data import Subset
    train_ds = Subset(ds, train_idxs.tolist())
    val_ds = Subset(ds, val_idxs.tolist())

    pin = dev.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers, pin_memory=pin)

    model = InverseKerrLindbladAE(base_channels=args.base_channels, predict_mode=args.predict_mode).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    polar_grid = None
    if args.use_polar_sidecar:
        polar_grid = make_polar_grid(ds.HW, Nr=args.sidecar_Nr, Nt=args.sidecar_Nt, device=dev)

    best = float("inf")
    epoch_rows = []
    byN_rows_all_epochs = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        tr = train_one_epoch(
            model, train_loader, opt, dev, polar_grid,
            args.w_img, args.w_param, args.w_polar, args.w_unit, args.w_mode,
            args.w_N_disc, args.N_disc_min, args.N_disc_max, args.N_disc_tau
        )

        va, byN_df = evaluate(
            model, val_loader, dev, polar_grid,
            args.w_img, args.w_param, args.w_polar, args.w_unit, args.w_mode,
            args.w_N_disc, args.N_disc_min, args.N_disc_max, args.N_disc_tau,
            train_n_max=train_n_max_value
        )

        print("  train:", tr)
        print("  val  :", va)

        epoch_rows.append({
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_chi_ang_mae_rad": tr["ang_mae_rad"],
            "train_N_round_mae": tr["N_round_mae"],
            "train_N_round_acc": tr["N_round_acc"],
            "val_loss": va["loss"],
            "val_chi_ang_mae_rad": va["ang_mae_rad"],
            "val_N_round_mae": va["N_round_mae"],
            "val_N_round_acc": va["N_round_acc"],
            "val_mode_acc": va.get("mode_acc", np.nan),
            "train_n_max": (train_n_max_value if train_n_max_value is not None else np.nan),
        })

        byN_epoch = byN_df.copy()
        byN_epoch.insert(0, "epoch", epoch)
        byN_epoch.insert(1, "train_n_max", (train_n_max_value if train_n_max_value is not None else np.nan))
        byN_rows_all_epochs.append(byN_epoch)

        ckpt = {
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "epoch": epoch,
            "train_stats": tr,
            "val_stats": va,
            "args": vars(args),
            "roots": [str(x) for x in args.data_dirs.split(";") if str(x).strip()],
            "train_n_max": train_n_max_value,
        }

        torch.save(ckpt, out_dir_run / f"ckpt_epoch_{epoch:03d}.pt")

        if va["loss"] < best:
            best = va["loss"]
            torch.save(ckpt, out_dir_run / "ckpt_best.pt")
            print(f"  [*] New best val loss={best:.6f} -> ckpt_best.pt")

        if args.write_excel:
            df_epoch = pd.DataFrame(epoch_rows)
            df_byN = pd.concat(byN_rows_all_epochs, ignore_index=True)

            df_epoch.to_csv(out_dir_run / "epoch_metrics.csv", index=False)
            df_byN.to_csv(out_dir_run / "val_metrics_by_N.csv", index=False)

            xlsx_path = out_dir_run / "training_logs.xlsx"
            with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
                df_epoch.to_excel(writer, sheet_name="epoch_metrics", index=False)
                df_byN.to_excel(writer, sheet_name="val_by_N", index=False)

    print(f"\n[done] Checkpoints in: {out_dir_run}")
    if args.write_excel:
        print(f"[done] Logs: {out_dir_run / 'training_logs.xlsx'}")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--data_dirs", required=True,
                    help="Semicolon separated dataset roots, example dir1;dir2;dir3")
    ap.add_argument("--csv", default="dataset.csv")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)

    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)

    # losses
    ap.add_argument("--w_img", type=float, default=1.0)
    ap.add_argument("--w_param", type=float, default=3.0)
    ap.add_argument("--w_polar", type=float, default=1.0)
    ap.add_argument("--w_unit", type=float, default=0.1)
    ap.add_argument("--w_mode", type=float, default=0.5,
                    help="Weight of mode classification loss (if enabled).")

    # discrete N regulariser
    ap.add_argument("--w_N_disc", type=float, default=0.05,
                    help="Weight of soft integer likeness penalty on N_pred. Set 0 to disable.")
    ap.add_argument("--N_disc_min", type=int, default=1,
                    help="Min integer N used in discrete penalty.")
    ap.add_argument("--N_disc_max", type=int, default=31,
                    help="Max integer N used in discrete penalty.")
    ap.add_argument("--N_disc_tau", type=float, default=0.25,
                    help="Softmin temperature for discrete N penalty (smaller means sharper).")

    # polar sidecars
    ap.add_argument("--use_polar_sidecar", action="store_true")
    ap.add_argument("--sidecar_suffix", type=str, default=".polar.npz")
    ap.add_argument("--sidecar_Nr", type=int, default=192)
    ap.add_argument("--sidecar_Nt", type=int, default=192)

    # split
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--train_n_max", type=int, default=None,
                    help="Single run: train on N<=train_n_max and validate on N>train_n_max (extrapolation).")

    # NEW sweep
    ap.add_argument("--train_n_max_list", type=str, default=None,
                    help='Comma separated list for sweep, example "5,10,15". Overrides --train_n_max.')

    # model
    ap.add_argument("--base_channels", type=int, default=32)
    ap.add_argument("--predict_mode", action="store_true",
                    help="Also learn 3 way decoherence type label loss dephase both.")

    # logging
    ap.add_argument("--write_excel", action="store_true",
                    help="Write epoch metrics plus per N validation metrics to CSV plus XLSX in out_dir.")

    args = ap.parse_args()

    roots = [x.strip() for x in args.data_dirs.split(";") if x.strip()]
    if len(roots) == 0:
        raise ValueError("No dataset roots parsed from --data_dirs")

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load dataset once for all runs
    ds = KerrMultiRootDataset(
        data_dirs=roots,
        csv_name=args.csv,
        use_polar_sidecar=args.use_polar_sidecar,
        sidecar_suffix=args.sidecar_suffix,
        include_mode_label=args.predict_mode,
    )
    print(f"[roots] {roots}")
    print(f"[dataset] total={len(ds)} Nmin={ds.df['N'].min()} Nmax={ds.df['N'].max()}")

    # decide sweep list
    sweep_list = parse_int_list(args.train_n_max_list)
    if sweep_list is None:
        sweep_list = [args.train_n_max]  # may be [None] for random split
    else:
        # enforce increasing unique values for sanity
        sweep_list = sorted(list(dict.fromkeys(sweep_list)))

    # run loop
    for tmax in sweep_list:
        if tmax is None:
            run_name = "run_randomsplit"
        else:
            run_name = f"run_trainNmax_{int(tmax):02d}"
        out_dir_run = out_dir / run_name

        print("\n" + "=" * 90)
        print(f"RUN: train_n_max = {tmax}")
        print(f"OUT: {out_dir_run}")
        print("=" * 90)

        run_training_once(args=args, ds=ds, dev=dev, out_dir_run=out_dir_run, train_n_max_value=tmax)


if __name__ == "__main__":
    main()
