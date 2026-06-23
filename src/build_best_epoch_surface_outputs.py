from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


RUN_RE = re.compile(r"run_trainNmax_(?P<K>\d+)$")


def parse_cap(run_dir: Path) -> int:
    match = RUN_RE.match(run_dir.name)
    if not match:
        raise ValueError(f"Cannot parse training cap from {run_dir.name}")
    return int(match.group("K"))


def load_best_epoch(run_dir: Path, criterion: str) -> tuple[int, pd.Series]:
    epoch_path = run_dir / "epoch_metrics.csv"
    if not epoch_path.exists():
        raise FileNotFoundError(epoch_path)

    epoch_df = pd.read_csv(epoch_path)
    if criterion not in epoch_df.columns:
        raise ValueError(f"{epoch_path} missing criterion column {criterion!r}")

    epoch_df = epoch_df.copy()
    epoch_df["epoch"] = pd.to_numeric(epoch_df["epoch"], errors="coerce")
    epoch_df[criterion] = pd.to_numeric(epoch_df[criterion], errors="coerce")
    epoch_df = epoch_df.dropna(subset=["epoch", criterion])
    if epoch_df.empty:
        raise ValueError(f"No valid rows in {epoch_path}")

    best_row = epoch_df.loc[epoch_df[criterion].idxmin()]
    return int(best_row["epoch"]), best_row


def collect_best_epoch_tables(run_logs_root: Path, criterion: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_rows = []
    summary_rows = []

    for run_dir in sorted(run_logs_root.glob("run_trainNmax_*"), key=parse_cap):
        cap = parse_cap(run_dir)
        best_epoch, best_epoch_row = load_best_epoch(run_dir, criterion)

        val_path = run_dir / "val_metrics_by_N.csv"
        if not val_path.exists():
            raise FileNotFoundError(val_path)

        val_df = pd.read_csv(val_path)
        val_df["epoch"] = pd.to_numeric(val_df["epoch"], errors="coerce")
        val_df["N"] = pd.to_numeric(val_df["N"], errors="coerce")
        best_val = val_df[val_df["epoch"].astype("Int64") == best_epoch].copy()
        if best_val.empty:
            raise ValueError(f"No validation rows for epoch {best_epoch} in {val_path}")

        for existing in ("run_name", "train_n_max", "best_epoch", "best_loss", "steps_away", "_source"):
            if existing in best_val.columns:
                best_val = best_val.drop(columns=[existing])

        best_val.insert(0, "run_name", run_dir.name)
        best_val.insert(1, "train_n_max", cap)
        best_val.insert(2, "best_epoch", best_epoch)
        best_val.insert(3, "best_loss", float(best_epoch_row[criterion]))
        best_val["steps_away"] = best_val["N"].astype(int) - cap
        best_val["_source"] = str(val_path)
        long_rows.append(best_val)

        summary_rows.append(
            {
                "run_name": run_dir.name,
                "train_n_max": cap,
                "best_epoch": best_epoch,
                "best_loss": float(best_epoch_row[criterion]),
                "n_rows_at_best_epoch": int(len(best_val)),
                "min_N": int(best_val["N"].min()),
                "max_N": int(best_val["N"].max()),
                "min_steps_away": int(best_val["steps_away"].min()),
                "max_steps_away": int(best_val["steps_away"].max()),
                "min_loss_mean": float(best_val["loss_mean"].min()),
                "max_loss_mean": float(best_val["loss_mean"].max()),
                "mean_loss_mean": float(best_val["loss_mean"].mean()),
                "all_rows_extrap": bool((best_val["steps_away"] > 0).all()),
            }
        )

    if not long_rows:
        raise RuntimeError(f"No run logs found under {run_logs_root}")

    long_df = pd.concat(long_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values("train_n_max")
    long_df = long_df.sort_values(["train_n_max", "steps_away", "N"]).reset_index(drop=True)
    return summary_df, long_df


def surface_model(xdata: tuple[np.ndarray, np.ndarray], A: float, b: float, c: float) -> np.ndarray:
    K, dN = xdata
    return A * np.exp(b * K + c * dN)


def fit_surface(long_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    K = long_df["train_n_max"].to_numpy(dtype=float)
    dN = long_df["steps_away"].to_numpy(dtype=float)
    y = long_df["loss_mean"].to_numpy(dtype=float)

    popt, pcov = curve_fit(
        surface_model,
        (K, dN),
        y,
        p0=[7.0, -0.04, 0.058],
        maxfev=200000,
    )
    A, b, c = [float(v) for v in popt]
    yhat = surface_model((K, dN), A, b, c)
    residual = y - yhat

    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    se = np.sqrt(np.diag(pcov))

    params = pd.DataFrame(
        [
            {
                "fit_success": True,
                "fit_message": "OK",
                "model_equation": "z(K, dN) = A * exp(b * K + c * dN)",
                "axis_mapping": "K=train_n_max, dN=steps_away",
                "A": A,
                "b": b,
                "c": c,
                "A_se": float(se[0]),
                "b_se": float(se[1]),
                "c_se": float(se[2]),
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
                "n_points": int(len(y)),
                "loss_min": float(np.min(y)),
                "loss_max": float(np.max(y)),
                "K_min": float(np.min(K)),
                "K_max": float(np.max(K)),
                "dN_min": float(np.min(dN)),
                "dN_max": float(np.max(dN)),
            }
        ]
    )

    fitted = long_df[
        ["run_name", "train_n_max", "best_epoch", "N", "steps_away", "loss_mean"]
    ].copy()
    fitted["fitted_loss_mean"] = yhat
    fitted["residual"] = residual
    fitted["abs_residual"] = np.abs(residual)

    residuals = fitted.sort_values("abs_residual", ascending=False).reset_index(drop=True)
    return params, fitted, residuals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_logs_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--criterion", default="val_loss")
    parser.add_argument("--exclude_cap", type=int, default=25)
    args = parser.parse_args()

    run_logs_root = Path(args.run_logs_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, long_df = collect_best_epoch_tables(run_logs_root, args.criterion)
    summary.to_csv(out_dir / "summary_best_epochs_all_caps.csv", index=False)
    long_df.to_csv(out_dir / "best_epoch_loss_by_N_long_all_caps.csv", index=False)

    pivot = long_df.pivot_table(
        index="steps_away",
        columns="train_n_max",
        values="loss_mean",
        aggfunc="mean",
    ).sort_index()
    pivot.to_csv(out_dir / "best_epoch_loss_pivot_all_caps.csv")

    fit_df = long_df[long_df["train_n_max"] != int(args.exclude_cap)].copy()
    summary_fit = summary[summary["train_n_max"] != int(args.exclude_cap)].copy()
    fit_df.to_csv(out_dir / f"best_epoch_loss_by_N_long_excluding_K{args.exclude_cap}.csv", index=False)
    summary_fit.to_csv(out_dir / f"summary_best_epochs_excluding_K{args.exclude_cap}.csv", index=False)

    params, fitted, residuals = fit_surface(fit_df)
    params.to_csv(out_dir / f"fitted_surface_params_excluding_K{args.exclude_cap}.csv", index=False)
    fitted.to_csv(out_dir / f"fitted_values_excluding_K{args.exclude_cap}.csv", index=False)
    residuals.to_csv(out_dir / f"residuals_excluding_K{args.exclude_cap}.csv", index=False)

    row = params.iloc[0]
    print(
        "Paper fit: "
        f"A={row['A']:.6f}, b={row['b']:.8f}, c={row['c']:.8f}, "
        f"R2={row['r2']:.6f}, RMSE={row['rmse']:.6f}, MAE={row['mae']:.6f}, "
        f"n={int(row['n_points'])}"
    )


if __name__ == "__main__":
    main()
