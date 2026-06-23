# Reproduction Commands

These commands document the pipeline corresponding to the submitted manuscript.

## Generate Raw Dataset

The raw data used for the reported cap sweep were stored locally as filename-encoded samples under:

`C:\Users\lthor\Desktop\Wignerfunctiondata\lindblad_out\samples`

Equivalent generation command:

```powershell
python .\src\gen_lindblad_kerr_dataset_indep_decoh_namedfiles.py `
  --mode generate `
  --out_dir "C:\Users\lthor\Desktop\Wignerfunctiondata\lindblad_out" `
  --balanced_per_n `
  --count_per_n 2001 `
  --n_min 1 `
  --n_max 50 `
  --kappa_min 0.0 `
  --kappa_max 0.25 `
  --gamma_phi_min 0.0 `
  --gamma_phi_max 0.25 `
  --decoh_dist uniform `
  --hw 512 `
  --xmax 10.0 `
  --t_final 1.0 `
  --t_steps 41 `
  --ode_nsteps 10000 `
  --atol 1e-8 `
  --rtol 1e-6 `
  --cutoff_delta 25 `
  --with_sidecars `
  --Nr 192 `
  --Nt 192 `
  --seed 123 `
  --fname_decimals 8
```

## Train Cap Sweep

The final runs used the sample directory directly so that parameters were parsed from the filenames:

```powershell
python .\src\train_kerr_multitask_lindblad_multiroot_excel_discreteN.py `
  --data_dirs "C:\Users\lthor\Desktop\Wignerfunctiondata\lindblad_out\samples" `
  --out_dir "C:\Users\lthor\Desktop\Wignerfunctiondata\TRAIN_sweep_from_filenames" `
  --epochs 50 `
  --batch 16 `
  --lr 3e-4 `
  --weight_decay 1e-4 `
  --device cuda `
  --num_workers 4 `
  --base_channels 32 `
  --use_polar_sidecar `
  --sidecar_Nr 192 `
  --sidecar_Nt 192 `
  --write_excel `
  --w_img 1.0 `
  --w_param 3.0 `
  --w_polar 1.0 `
  --w_unit 0.1 `
  --w_N_disc 0.05 `
  --N_disc_min 1 `
  --N_disc_max 60 `
  --N_disc_tau 0.25 `
  --train_n_max_list "8,9,10,11,12,13,14,15,16,17,20,22,25,27,30,32,35,37,40,42,44,46,47,48,49"
```

The actual runs were launched in several batches; checkpoint metadata records the batch lists used. The processed logs in this repository are the logs used for the paper.

## Build Paper Fit

```powershell
python .\src\build_best_epoch_surface_outputs.py `
  --run_logs_root .\processed_outputs\run_logs `
  --out_dir .\processed_outputs\best_epoch_surface_outputs_paper_fit `
  --exclude_cap 25
```
