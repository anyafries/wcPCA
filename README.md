# TODOs for version 2

1. Update reproducibility of sampling data. 
      - Issue: `generate_data` in `simulations/sim5_maxmc.py` samples with
        `rng.multivariate_normal(..., method='eigh')`, which eigendecomposes each
        rank-10 covariance. When two eigenvalues are nearly equal, the returned
        eigenvectors, and hence the samples, depend on the number of BLAS threads.
        With the same seed, 32 of the 100 sim5 configs get different data under
        1 vs 64 threads (each thread count is reproducible on its own).
      - Potential solution: sample from the known factor instead of decomposing the covariance.
          - `utils.get_random_covs` builds `C = Qtilde @ Lambda_tilde @ Qtilde.T`, then
            divides by `trace(C)`. Add an option (e.g. `return_factors=True`) that also
            returns `F = Qtilde @ sqrt(Lambda_tilde) / sqrt(trace(C))` (p x 2*rank), so
            `C = F @ F.T`. Keep the default return unchanged: sim1-4 and `comparison/`
            call it too.
          - In `sim5_maxmc.py`: scale `F` like the covs (`F * NORM_CST`), pass factors
            instead of covs through `make_covs`, `generate_data` and `eval_on_test_cov`,
            and sample `X = Z @ F.T` with `Z = rng.standard_normal((nrow, F.shape[1]))`.
            Compute it as `np.einsum('nk,pk->np', Z, F)`: in a trial this gave
            bit-identical data across thread counts for 96 of 100 configs (the rest
            differed by ~1e-16), vs 0 of 100 with `@`.
          - Test envs are the training covs while `N_TEST_ENVS = 0`. For convex-hull test
            envs `sum_k w_k C_k`, the exact factor is `np.hstack([sqrt(w_k) * F_k])`, so
            `sample_from_convex_hull` would need to return its weights.
      - Check: generate the data of all 100 configs with `OMP_NUM_THREADS=1` and with 64
        threads; they should agree to ~1e-15.
      - Consequences:
          - Every draw changes, so results are comparable to the old ones only in
            distribution, not point by point. All figures must be regenerated.
          - Cache file names don't record the sampler, and `s{seed}_h{h}_minpca_r.npz`
            doesn't depend on any setting, so old cache files would be silently reused
            with the new data. Use a new results subdirectory (e.g. a suffix on `SUBDIR`)
            or delete the old cache.
      - Possibly also affected (not checked): `sim3_finite_sample.py`, `sim4_het_noise.py`
        and `sim5_maxmc_mcam.py` also call `multivariate_normal` on `get_random_covs` covariances.

2. Consistent `n_restarts` for minPCA

3. Go through issues in the paper one by one

# Worst-case low-rank approximations (wcPCA)

This repository contains the code for the research paper [Worst-case low-rank approximations](https://arxiv.org/abs/2603.11304).

## Setup

1. Create a virtual environment

```bash
python -m venv venv_wcPCA
source venv_wcPCA/bin/activate
```

2. Install the [minPCA package](https://github.com/anyafries/minPCA)

```bash
# Navigate to where you want to clone minPCA
git clone https://github.com/anyafries/minPCA.git
cd minPCA
pip install . --extra-index-url https://download.pytorch.org/whl/cpu
```

3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

## Repository Structure

```
worst-case-low-rank-approx/
├── simulations/           # Synthetic experiments validating theory and empirical behavior
├── comparison/            # Benchmarks against Fair PCA and StablePCA
├── application/           # Real-data applications (FLUXNET, ecosystem data)
├── jmlr.mplstyle          # Matplotlib style for publication figures
└── README.md
```

All scripts cache results in a `results/` subdirectory and save figures to `figures/`. Pass `--rerun` to force recomputation from scratch.

### Simulations

| Section/Figure in the paper | Script | Figure file |
|---|---|---|
| Figure 2 | `illustrative_example.py` | `figures/eg-minpca.png` |
| Section 5.1.1. (Figure 3) | `sim1_theoretical.py` | `figures/sim1_theoretical.png` |
| Section 5.1.2. (Figure 4) | `sim2_avg_vs_wc.py` | `figures/sim2_avg_vs_wc_relative.png` |
| Section 5.1.3. (Figure 5) | `sim3_finite_sample.py` | `figures/sim3_finite_sample.png` |
| Section 5.1.4. (Figure 6) | `sim4_het_noise.py` | `figures/sim4_het_noise_*.pdf` |
| Section 5.1.5. (Figure 7 and B.iii) | `sim5_maxmc.py` | `figures/sim5_*.png` |
<!-- | Section 5.1.2. (Figure 4) | `sim_maxrcs_two_solutions.py` | `figures/` -->

Usage:
```bash
cd simulations

python illustrative_example.py
python sim1_theoretical.py          # or --rerun to recompute
python sim2_avg_vs_wc.py
python sim3_finite_sample.py
python sim4_het_noise.py
python sim5_maxmc.py
```

### Comparison with other optimization schemes (Appendix B.2.1.)

See [`comparison/`](https://github.com/anyafries/wcPCA/tree/main/comparison) for details. Compares our projected gradient descent against [FairPCA](https://github.com/SDPforAll/multiCriteriaDimReduction) (Tantipongpipat et al., NeurIPS 2019) and [StablePCA](https://github.com/zywang0701/StablePCA) (Wang et al., 2026).

### Applications

Section 6.1. corresponds to the directory `fluxnet/`. 
Data are available upon reasonable request.
Running the following produces Figures 1, 8, C.i, and C.ii.

```bash
cd application/fluxnet
python fluxnet_analysis.py          # or --rerun
```

Section 6.2. corresponds to the directory `ecosystem/`. 
Data is available from the original paper of [Migliavacca et al. (2021)](https://www.nature.com/articles/s41586-021-03939-9): navigate to https://zenodo.org/records/5153538, where their code and data is stored. Download `data/InputDataMigliavacca2021.csv` and copy this to `applications/ecosystem/data`. Then, run `prepare_data.R` to add continent information.
Thereafter, running the following produces Figure 9 and Figure C.iii.

```bash
cd ../ecosystem
python ecosystem_analysis.py        # or --rerun
```

## Citation

If you use this code, please cite:

```bibtex
@misc{Fries2026,
      title={Worst-case low-rank approximations}, 
      author={Anya Fries and Markus Reichstein and David Blei and Jonas Peters},
      year={2026},
      eprint={2603.11304},
      archivePrefix={arXiv},
      primaryClass={stat.ML},
      url={https://arxiv.org/abs/2603.11304}, 
}
```

## License

See [LICENSE](LICENSE).
