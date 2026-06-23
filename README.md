# Machine Learning Inversion of Decoherent Kerr-Generated Wigner Functions

This repository contains the code, commands, filename-derived metadata, run logs and processed outputs supporting the manuscript:

`Machine Learning Inversion of Decoherent Kerr-Generated Wigner Functions Across Photon Number and Nonlinearity`

The raw Wigner image dataset is not included in Git because the local image store is approximately 103 GB. The repository is structured so that the raw dataset can either be regenerated from the generator script or reconstructed locally from the filename-encoded samples if the data folder is available.

## What Is Included

- `src/gen_lindblad_kerr_dataset_indep_decoh_namedfiles.py`: exact generator source used for the filename-encoded Lindblad Kerr Wigner dataset.
- `src/train_kerr_multitask_lindblad_multiroot_excel_discreteN.py`: exact cap-sweep training source used for the reported runs.
- `processed_outputs/run_logs/`: per-cap `epoch_metrics.csv` and `val_metrics_by_N.csv` logs for the 25 cap runs used in the paper.
- `processed_outputs/frozen_outputs_used_for_figures/`: frozen processed outputs used by the manuscript-building workflow.
- `src/build_best_epoch_surface_outputs.py`: rebuilds the best-epoch tables and the paper's exponential surface fit excluding `K=25`.
- `src/build_dataset_index_from_filenames.py`: rebuilds a clean 100,050-row metadata index from the filename-encoded raw samples.

## Raw Data Provenance

The paper's cap-sweep checkpoints used the sample directory:

`C:\Users\lthor\Desktop\Wignerfunctiondata\lindblad_out\samples`

The saved checkpoint metadata for the reported runs records this data root and confirms the following common settings:

- `epochs=50`
- `batch=16`
- `lr=3e-4`
- `weight_decay=1e-4`
- `base_channels=32`
- `use_polar_sidecar=True`
- `sidecar_Nr=192`
- `sidecar_Nt=192`
- `predict_mode=False`
- `w_img=1.0`
- `w_param=3.0`
- `w_polar=1.0`
- `w_unit=0.1`
- `w_N_disc=0.05`
- `N_disc_min=1`
- `N_disc_max=60`
- `N_disc_tau=0.25`

The local raw sample folder contains:

- 100,050 Cartesian `.npz` Wigner images.
- 100,050 `.polar.npz` sidecar files.
- 2,001 Cartesian samples for every integer photon number `N=1..50`.

The local `dataset.csv` beside the raw data is incomplete, so the training runs used the training script's filename-parsing mode by pointing `--data_dirs` directly at the `samples` folder. The filenames encode `N`, `chi`, `kappa` and `gamma_phi`.

## Reproducing The Reported Fit

From the repository root:

```powershell
python .\src\build_best_epoch_surface_outputs.py `
  --run_logs_root .\processed_outputs\run_logs `
  --out_dir .\processed_outputs\best_epoch_surface_outputs_paper_fit `
  --exclude_cap 25
```

Expected key output for the paper fit:

- `n_points = 556`
- `A = 6.982581`
- `b = -0.038091`
- `c = 0.057616`
- `R^2 = 0.898944`
- `RMSE = 3.707718`
- `MAE = 2.767470`

These correspond to the rounded manuscript values `A=6.9826`, `b=-0.03809`, `c=0.05762`, `R^2=0.8989`.

## Regenerating The Filename-Derived Data Index

If the raw samples are available locally:

```powershell
python .\src\build_dataset_index_from_filenames.py `
  --samples_dir "C:\Users\lthor\Desktop\Wignerfunctiondata\lindblad_out\samples" `
  --out_csv .\data_index\dataset_index_from_filenames.csv `
  --counts_csv .\data_index\dataset_counts_by_N.csv
```

This creates a complete metadata table derived from the actual filenames rather than the incomplete local `dataset.csv`.

## Notes

The processed outputs and run logs are sufficient to reproduce the descriptive cap-distance analysis and the exponential surface reported in the manuscript. Re-running the full simulation and training workflow requires substantial compute time, GPU availability, and approximately 103 GB of local storage for the raw Wigner images and polar sidecars.
