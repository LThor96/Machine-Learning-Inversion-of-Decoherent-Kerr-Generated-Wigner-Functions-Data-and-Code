import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    class tqdm:
        def __init__(self, it=None, total=None, desc=None): self.it = it
        def __iter__(self): return iter(self.it)
        def update(self, *a, **k): pass
        def close(self): pass

# QuTiP imports (required)
try:
    import qutip as qt
except Exception as e:  # pragma: no cover
    raise ImportError(
        "QuTiP is required for full Lindblad generation. Install via:\n"
        "  pip install qutip\n"
        f"Original error: {e}"
    )




# -------------------------------------------------------------------------
# Filename helpers (so each saved Wigner file encodes the parameters used)
# -------------------------------------------------------------------------
def _fmt_float_for_fname(x: float, nd: int = 5) -> str:
    """
    Make a Windows-safe short float token.
    Examples:
      1.23456  -> "1p23456"
      0.00010  -> "0p00010"
      -0.5     -> "m0p50000"
    """
    s = f"{float(x):.{nd}f}"
    s = s.replace("-", "m").replace(".", "p")
    return s


def make_sample_fname(idx: int, n_photons: int, chi: float, kappa: float, gamma_phi: float, nd: int = 5) -> str:
    """
    Encode the key simulation settings into the filename.
    We keep an index suffix to guarantee uniqueness even if rounding collides.
    """
    chi_s = _fmt_float_for_fname(chi, nd)
    k_s = _fmt_float_for_fname(kappa, nd)
    g_s = _fmt_float_for_fname(gamma_phi, nd)
    return f"N{int(n_photons):02d}_chi{chi_s}_k{k_s}_g{g_s}_i{int(idx):07d}.npz"
# -------------------------------------------------------------------------
# Polar helper (optional sidecar)
# -------------------------------------------------------------------------
def cart_to_polar_simple(W, Nr=192, Nt=192):
    """Fast CPU polar resampling (bilinear-ish via mapped indices)."""
    H, Wc = W.shape
    cy, cx = (H - 1) / 2.0, (Wc - 1) / 2.0
    rmax = 0.95 * (min(H, Wc) / 2.0)

    rs = np.linspace(0, rmax, Nr, dtype=np.float32)
    ts = np.linspace(-math.pi, math.pi, Nt, endpoint=False, dtype=np.float32)

    yy = cy + rs[:, None] * np.sin(ts)[None, :]
    xx = cx + rs[:, None] * np.cos(ts)[None, :]

    y0 = np.clip(np.floor(yy).astype(np.int32), 0, H - 2)
    x0 = np.clip(np.floor(xx).astype(np.int32), 0, Wc - 2)
    dy = yy - y0
    dx = xx - x0

    Ia = W[y0,     x0    ]
    Ib = W[y0,     x0 + 1]
    Ic = W[y0 + 1, x0    ]
    Id = W[y0 + 1, x0 + 1]
    Wp = (Ia * (1 - dx) * (1 - dy)
          + Ib * dx * (1 - dy)
          + Ic * (1 - dx) * dy
          + Id * dx * dy).astype(np.float32)

    mn, mx = float(Wp.min()), float(Wp.max())
    if mx - mn < 1e-12:
        return np.zeros_like(Wp, dtype=np.float32)
    return (Wp - mn) / (mx - mn)


# -------------------------------------------------------------------------
# Lindblad Kerr simulator
# -------------------------------------------------------------------------
def build_operators(dim: int):
    """Precompute ladder operator, number operator, identity for a given cutoff dim."""
    a = qt.destroy(dim)
    n = a.dag() * a
    I = qt.qeye(dim)
    # H0 such that H = chi * H0 (since H = (chi/2) * n(n - I))
    H0 = 0.5 * n * (n - I)
    return a, n, I, H0


def simulate_kerr_lindblad_wigner(
    dim: int,
    N_mean: float,
    chi: float,
    kappa: float,
    gamma_phi: float,
    hw: int,
    xmax: float,
    t_final: float,
    t_steps: int,
    options_nsteps: int,
    atol: float,
    rtol: float,
) -> np.ndarray:
    """
    Simulate Kerr evolution under open-system Lindblad dynamics and return Wigner image.

    Initial state: coherent state |alpha> with alpha = sqrt(N_mean) (real, phase fixed).
    Time: integrate from t=0 to t=t_final, return final state's Wigner W(x,p).

    Interpretation of kappa and gamma_phi:
    - Both are rates with units of 1/time in your chosen time units.
    - In this script, time is dimensionless unless you define a physical scaling.
      With t_final=1, values ~O(1) correspond to strong decoherence over the evolution.
    """
    a, n, I, H0 = build_operators(dim)
    H = float(chi) * H0

    c_ops = []
    if kappa > 0.0:
        c_ops.append(math.sqrt(float(kappa)) * a)   # loss
    if gamma_phi > 0.0:
        c_ops.append(math.sqrt(float(gamma_phi)) * n)  # dephasing

    alpha = math.sqrt(max(0.0, float(N_mean)))
    psi0 = qt.coherent(dim, alpha)
    rho0 = qt.ket2dm(psi0)

    t_steps = max(3, int(t_steps))
    tlist = np.linspace(0.0, float(t_final), t_steps)

    opts = qt.Options(
        nsteps=int(options_nsteps),
        atol=float(atol),
        rtol=float(rtol),
        store_states=True,
        progress_bar=None,
    )
    res = qt.mesolve(H, rho0, tlist, c_ops, e_ops=[], options=opts)
    rhoT = res.states[-1]

    xvec = np.linspace(-float(xmax), float(xmax), int(hw))
    W = qt.wigner(rhoT, xvec, xvec)
    return np.asarray(W, dtype=np.float32)


def sample_rate(rng: np.random.Generator, lo: float, hi: float, dist: str) -> float:
    """Sample a non-negative decoherence rate."""
    lo = float(lo); hi = float(hi)
    if hi < lo:
        raise ValueError(f"Invalid range: {lo}..{hi}")
    if dist == "uniform":
        return float(rng.uniform(lo, hi))
    if dist == "loguniform":
        if lo <= 0.0:
            raise ValueError("loguniform requires *_min > 0 (cannot take log of 0).")
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    raise ValueError(f"Unknown --decoh_dist: {dist}")


# -------------------------------------------------------------------------
# Generation loop: exactly count_per_n samples per N (flush every K)
# -------------------------------------------------------------------------
def run_generate_balanced_per_n(args):
    out_dir = Path(args.out_dir)
    samp_dir = out_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / args.csv_name

    rng = np.random.default_rng(args.seed)

    dim = int(args.n_max + args.cutoff_delta)
    if dim < (args.n_max + 5):
        raise ValueError("cutoff dimension seems too small; increase --cutoff_delta")

    csv_exists = csv_path.exists() and (csv_path.stat().st_size > 0)
    header = not csv_exists

    total = (args.n_max - args.n_min + 1) * args.count_per_n
    pbar = tqdm(total=total, desc="Generating Lindblad Kerr Wigner dataset")

    rows_batch = []
    idx = 0

    def flush_rows():
        nonlocal rows_batch, header
        if not rows_batch:
            return
        df = pd.DataFrame(rows_batch)
        df.to_csv(csv_path, mode="a", header=header, index=False)
        header = False
        rows_batch = []

    for n_ph in range(args.n_min, args.n_max + 1):
        for _ in range(args.count_per_n):
            chi = float(rng.uniform(args.chi_min, args.chi_max))
            # NEW: sample kappa and gamma_phi independently
            kappa = sample_rate(rng, args.kappa_min, args.kappa_max, args.decoh_dist)
            gamma_phi = sample_rate(rng, args.gamma_phi_min, args.gamma_phi_max, args.decoh_dist)

            fname = "samples/" + make_sample_fname(idx, n_ph, chi, kappa, gamma_phi, nd=args.fname_decimals)
            npz_path = out_dir / fname

            if npz_path.exists() and not args.overwrite:
                rows_batch.append({
                    "file": fname,
                    "chi": chi,
                    "n_photons": int(n_ph),
                    "kappa": kappa,
                    "gamma_phi": gamma_phi,
                })
                idx += 1
                pbar.update(1)
                if (idx % args.flush_every) == 0:
                    flush_rows()
                continue

            W = simulate_kerr_lindblad_wigner(
                dim=dim,
                N_mean=float(n_ph),
                chi=chi,
                kappa=kappa,
                gamma_phi=gamma_phi,
                hw=args.hw,
                xmax=args.xmax,
                t_final=args.t_final,
                t_steps=args.t_steps,
                options_nsteps=args.ode_nsteps,
                atol=args.atol,
                rtol=args.rtol,
            )

            if args.noise_level > 0.0:
                noise = float(args.noise_level) * rng.standard_normal(size=W.shape).astype(np.float32)
                W = (W + noise).astype(np.float32)

            np.savez_compressed(npz_path, W=W)

            rows_batch.append({
                "file": fname,
                "chi": chi,
                "n_photons": int(n_ph),
                "kappa": kappa,
                "gamma_phi": gamma_phi,
            })

            if args.with_sidecars:
                sidecar = npz_path.with_suffix(".polar.npz")
                if (not sidecar.exists()) or args.overwrite:
                    Wpolar = cart_to_polar_simple(W, Nr=args.Nr, Nt=args.Nt)
                    np.savez_compressed(sidecar, Wpolar=Wpolar, Nr=args.Nr, Nt=args.Nt)

            idx += 1
            pbar.update(1)

            if (idx % args.flush_every) == 0:
                flush_rows()

    flush_rows()
    pbar.close()
    print(f"[done] wrote dataset to: {csv_path}")
    print(f"[done] images in: {samp_dir}")


# -------------------------------------------------------------------------
# Sidecars-only (for existing dataset)
# -------------------------------------------------------------------------
def run_sidecars_only(args):
    out_dir = Path(args.out_dir)
    csv_path = out_dir / args.csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if "file" not in df.columns:
        raise ValueError(f"CSV {csv_path} must have a 'file' column")

    files = df["file"].tolist()
    out_count = 0

    pbar = tqdm(files, total=len(files), desc="Sidecars-only: computing polar W")
    for rel in pbar:
        npz_path = out_dir / rel
        sidecar = npz_path.with_suffix(".polar.npz")
        if sidecar.exists() and not args.overwrite:
            continue

        if not npz_path.exists():
            raise FileNotFoundError(f"Missing image file referenced in CSV: {npz_path}")

        with np.load(npz_path, mmap_mode="r") as d:
            W = d["W"].astype(np.float32, copy=False)

        Wpolar = cart_to_polar_simple(W, Nr=args.Nr, Nt=args.Nt)
        np.savez_compressed(sidecar, Wpolar=Wpolar, Nr=args.Nr, Nt=args.Nt)

        out_count += 1
        if out_count % 50 == 0:
            pbar.set_postfix_str(f"written={out_count}")

    pbar.close()
    print(f"[sidecars] wrote/updated {out_count} sidecars in {out_dir / 'samples'}")


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--mode", choices=["generate", "sidecars"], default="generate")
    ap.add_argument("--out_dir", required=True)

    # generation controls
    ap.add_argument("--balanced_per_n", action="store_true", help="Generate exactly count_per_n per N.")
    ap.add_argument("--count_per_n", type=int, default=1001)
    ap.add_argument("--flush_every", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--seed", type=int, default=123)

    # N range
    ap.add_argument("--n_min", type=int, default=1)
    ap.add_argument("--n_max", type=int, default=31)

    # chi range [0,2pi)
    ap.add_argument("--chi_min", type=float, default=0.0)
    ap.add_argument("--chi_max", type=float, default=2.0 * math.pi)

    # NEW: independent ranges for kappa and gamma_phi (expanded defaults)
    ap.add_argument("--kappa_min", type=float, default=0.0)
    ap.add_argument("--kappa_max", type=float, default=0.50)
    ap.add_argument("--gamma_phi_min", type=float, default=0.0)
    ap.add_argument("--gamma_phi_max", type=float, default=0.50)
    ap.add_argument("--decoh_dist", choices=["uniform", "loguniform"], default="uniform",
                    help="How to sample kappa/gamma_phi within their ranges.")

    # simulation grid / FOV
    ap.add_argument("--hw", type=int, default=512)
    ap.add_argument("--xmax", type=float, default=10.0, help="Half-width of phase-space window in x and p.")

    # time integration
    ap.add_argument("--t_final", type=float, default=1.0, help="Final time.")
    ap.add_argument("--t_steps", type=int, default=41, help="Number of time points in tlist.")
    ap.add_argument("--ode_nsteps", type=int, default=10000)
    ap.add_argument("--atol", type=float, default=1e-8)
    ap.add_argument("--rtol", type=float, default=1e-6)

    # truncation dimension
    ap.add_argument("--cutoff_delta", type=int, default=25,
                    help="Hilbert space cutoff: dim = n_max + cutoff_delta.")

    # optional noise (measurement noise)
    ap.add_argument("--noise_level", type=float, default=0.0)

    # sidecars
    ap.add_argument("--with_sidecars", action="store_true")
    ap.add_argument("--Nr", type=int, default=192)
    ap.add_argument("--Nt", type=int, default=192)

    # misc
    ap.add_argument("--csv_name", type=str, default="dataset.csv")

    # filename formatting
    ap.add_argument("--fname_decimals", type=int, default=5,
                    help="Decimal places used when encoding chi/kappa/gamma_phi into filenames.")

    args = ap.parse_args()

    if args.mode == "generate":
        if not args.balanced_per_n:
            raise ValueError("Use --balanced_per_n for generation in this script.")
        run_generate_balanced_per_n(args)
    else:
        run_sidecars_only(args)


if __name__ == "__main__":
    main()
