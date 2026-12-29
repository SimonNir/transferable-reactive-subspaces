# Origin of the test fixtures

Extracted by `scripts/make_test_fixtures.py` from the data archive of the paper; paths are relative to that archive. Arrays are stored unchanged.

Units: geometries Å, energies Ha, `gradients_bohr` Ha/a0, `*_bohr` Hessians Ha/a0², reduced Hessians and curvatures Ha/Å². `log_*` are the per-step columns of the geomeTRIC log (NaN where the step has no such value).

| Fixture | Fields | Run | File | Lines |
|---|---|---|---|---|
| claisen_d14 | gradients_bohr | 03_trs_optimizations/claisen_d14, job 5581185 | 03_trs_optimizations/claisen_d14/controller_5581185.out | 78–410 |
| claisen_d14 | log_*, converged | 03_trs_optimizations/claisen_d14, job 5581185 | 03_trs_optimizations/claisen_d14/geometric_run/geometric_opt.log | 403–443 |
| claisen_d14 | symbols, frames, energies | 03_trs_optimizations/claisen_d14, job 5581185 | 03_trs_optimizations/claisen_d14/geometric_run/trajectory_target_energies.xyz | all |
| claisen_d14 | H0_bohr | 03_trs_optimizations/claisen_d14, job 5581185 | 03_trs_optimizations/claisen_d14/geometric_run/initial_hessian_cart_bohr.txt | all |
| claisen_d14 | H_final_bohr | 03_trs_optimizations/claisen_d14, job 5581185 | 03_trs_optimizations/claisen_d14/geometric_run/final_bofill_hessian_cart.txt | all |
| claisen_d14 | start | 03_trs_optimizations/claisen_d14 | 03_trs_optimizations/claisen_d14/geometric_run/saddle_aligned.xyz | all |
| claisen_d23 | gradients_bohr | 03_trs_optimizations/claisen_d23, job 5581186 | 03_trs_optimizations/claisen_d23/controller_5581186.out | 103–338 |
| claisen_d23 | log_*, converged | 03_trs_optimizations/claisen_d23, job 5581186 | 03_trs_optimizations/claisen_d23/geometric_run/geometric_opt.log | 403–433 |
| claisen_d23 | symbols, frames, energies | 03_trs_optimizations/claisen_d23, job 5581186 | 03_trs_optimizations/claisen_d23/geometric_run/trajectory_target_energies.xyz | all |
| claisen_d23 | H0_bohr | 03_trs_optimizations/claisen_d23, job 5581186 | 03_trs_optimizations/claisen_d23/geometric_run/initial_hessian_cart_bohr.txt | all |
| claisen_d23 | H_final_bohr | 03_trs_optimizations/claisen_d23, job 5581186 | 03_trs_optimizations/claisen_d23/geometric_run/final_bofill_hessian_cart.txt | all |
| claisen_d23 | start | 03_trs_optimizations/claisen_d23 | 03_trs_optimizations/claisen_d23/geometric_run/saddle_aligned.xyz | all |
| claisen_d31 | gradients_bohr | 03_trs_optimizations/claisen_d31, job 5581187 | 03_trs_optimizations/claisen_d31/controller_5581187.out | 122–445 |
| claisen_d31 | log_*, converged | 03_trs_optimizations/claisen_d31, job 5581187 | 03_trs_optimizations/claisen_d31/geometric_run/geometric_opt.log | 403–443 |
| claisen_d31 | symbols, frames, energies | 03_trs_optimizations/claisen_d31, job 5581187 | 03_trs_optimizations/claisen_d31/geometric_run/trajectory_target_energies.xyz | all |
| claisen_d31 | H0_bohr | 03_trs_optimizations/claisen_d31, job 5581187 | 03_trs_optimizations/claisen_d31/geometric_run/initial_hessian_cart_bohr.txt | all |
| claisen_d31 | H_final_bohr | 03_trs_optimizations/claisen_d31, job 5581187 | 03_trs_optimizations/claisen_d31/geometric_run/final_bofill_hessian_cart.txt | all |
| claisen_d31 | start | 03_trs_optimizations/claisen_d31 | 03_trs_optimizations/claisen_d31/geometric_run/saddle_aligned.xyz | all |
| claisen_full | gradients_bohr | 04_reference_optimizations/claisen_full, job 5570440 | 04_reference_optimizations/claisen_full/controller_5570440.out | 36–334 |
| claisen_full | log_*, converged | 04_reference_optimizations/claisen_full, job 5570440 | 04_reference_optimizations/claisen_full/geometric_run/geometric_opt.log | 404–444 |
| claisen_full | symbols, frames, energies | 04_reference_optimizations/claisen_full, job 5570440 | 04_reference_optimizations/claisen_full/geometric_run/trajectory_target_energies.xyz | all |
| claisen_full | H0_bohr | 04_reference_optimizations/claisen_full, job 5570440 | 04_reference_optimizations/claisen_full/geometric_run/initial_hessian_cart_bohr.txt | all |
| claisen_full | H_final_bohr | 04_reference_optimizations/claisen_full, job 5570440 | 04_reference_optimizations/claisen_full/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d3 | gradients_bohr | 03_trs_optimizations/cope_d3, job 10985414 | 03_trs_optimizations/cope_d3/controller_10985414.out | 115–526 |
| cope_d3 | log_*, converged | 03_trs_optimizations/cope_d3, job 10985414 | 03_trs_optimizations/cope_d3/geometric_run/geometric_opt.log | 997–1085 |
| cope_d3 | symbols, frames, energies | 03_trs_optimizations/cope_d3, job 10985414 | 03_trs_optimizations/cope_d3/geometric_run/trajectory_target_energies.xyz | all |
| cope_d3 | H0_bohr | 03_trs_optimizations/cope_d3, job 10985414 | 03_trs_optimizations/cope_d3/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d3 | H_final_bohr | 03_trs_optimizations/cope_d3, job 10985414 | 03_trs_optimizations/cope_d3/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d3 | start | 03_trs_optimizations/cope_d3 | 03_trs_optimizations/cope_d3/geometric_run/saddle_aligned.xyz | all |
| cope_d13 | gradients_bohr | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/controller_11376584.out | 61–451 |
| cope_d13 | level_offsets | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/controller_11376584.out | 348–348 |
| cope_d13 | log_*, converged | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/geometric_run/geometric_opt.log | 997–1098 |
| cope_d13 | symbols, frames, energies | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/geometric_run/trajectory_target_energies.xyz | all |
| cope_d13 | H0_bohr | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d13 | H_final_bohr | 03_trs_optimizations/cope_d13, job 11376584 | 03_trs_optimizations/cope_d13/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d13 | start | 03_trs_optimizations/cope_d13 | 03_trs_optimizations/cope_d13/geometric_run/saddle_aligned.xyz | all |
| cope_d37 | gradients_bohr | 03_trs_optimizations/cope_d37, job 11376587 | 03_trs_optimizations/cope_d37/controller_11376587.out | 61–671 |
| cope_d37 | log_*, converged | 03_trs_optimizations/cope_d37, job 11376587 | 03_trs_optimizations/cope_d37/geometric_run/geometric_opt.log | 997–1104 |
| cope_d37 | symbols, frames, energies | 03_trs_optimizations/cope_d37, job 11376587 | 03_trs_optimizations/cope_d37/geometric_run/trajectory_target_energies.xyz | all |
| cope_d37 | H0_bohr | 03_trs_optimizations/cope_d37, job 11376587 | 03_trs_optimizations/cope_d37/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d37 | H_final_bohr | 03_trs_optimizations/cope_d37, job 11376587 | 03_trs_optimizations/cope_d37/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d37 | start | 03_trs_optimizations/cope_d37 | 03_trs_optimizations/cope_d37/geometric_run/saddle_aligned.xyz | all |
| cope_d3_coupled | gradients_bohr | 03_trs_optimizations/cope_d3_coupled, job 10985411 | 03_trs_optimizations/cope_d3_coupled/controller_10985411.out | 120–682 |
| cope_d3_coupled | log_*, converged | 03_trs_optimizations/cope_d3_coupled, job 10985411 | 03_trs_optimizations/cope_d3_coupled/geometric_run/geometric_opt.log | 997–1140 |
| cope_d3_coupled | symbols, frames, energies | 03_trs_optimizations/cope_d3_coupled, job 10985411 | 03_trs_optimizations/cope_d3_coupled/geometric_run/trajectory_target_energies.xyz | all |
| cope_d3_coupled | H0_bohr | 03_trs_optimizations/cope_d3_coupled, job 10985411 | 03_trs_optimizations/cope_d3_coupled/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d3_coupled | H_final_bohr | 03_trs_optimizations/cope_d3_coupled, job 10985411 | 03_trs_optimizations/cope_d3_coupled/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d3_coupled | start | 03_trs_optimizations/cope_d3_coupled | 03_trs_optimizations/cope_d3_coupled/geometric_run/saddle_aligned.xyz | all |
| cope_d13_coupled | gradients_bohr | 03_trs_optimizations/cope_d13_coupled, job 6265842 | 03_trs_optimizations/cope_d13_coupled/controller_6265842.out | 128–826 |
| cope_d13_coupled | log_*, converged | 03_trs_optimizations/cope_d13_coupled, job 6265842 | 03_trs_optimizations/cope_d13_coupled/geometric_run/geometric_opt.log | 998–1147 |
| cope_d13_coupled | symbols, frames, energies | 03_trs_optimizations/cope_d13_coupled, job 6265842 | 03_trs_optimizations/cope_d13_coupled/geometric_run/trajectory_target_energies.xyz | all |
| cope_d13_coupled | H0_bohr | 03_trs_optimizations/cope_d13_coupled, job 6265842 | 03_trs_optimizations/cope_d13_coupled/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d13_coupled | H_final_bohr | 03_trs_optimizations/cope_d13_coupled, job 6265842 | 03_trs_optimizations/cope_d13_coupled/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d13_coupled | start | 03_trs_optimizations/cope_d13_coupled | 03_trs_optimizations/cope_d13_coupled/geometric_run/saddle_aligned.xyz | all |
| cope_d37_coupled | gradients_bohr | 03_trs_optimizations/cope_d37_coupled, job 6301835 | 03_trs_optimizations/cope_d37_coupled/controller_6301835.out | 187–1794 |
| cope_d37_coupled | log_*, converged | 03_trs_optimizations/cope_d37_coupled, job 6301835 | 03_trs_optimizations/cope_d37_coupled/geometric_run/geometric_opt.log | 998–1181 |
| cope_d37_coupled | symbols, frames, energies | 03_trs_optimizations/cope_d37_coupled, job 6301835 | 03_trs_optimizations/cope_d37_coupled/geometric_run/trajectory_target_energies.xyz | all |
| cope_d37_coupled | H0_bohr | 03_trs_optimizations/cope_d37_coupled, job 6301835 | 03_trs_optimizations/cope_d37_coupled/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_d37_coupled | H_final_bohr | 03_trs_optimizations/cope_d37_coupled, job 6301835 | 03_trs_optimizations/cope_d37_coupled/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_d37_coupled | start | 03_trs_optimizations/cope_d37_coupled | 03_trs_optimizations/cope_d37_coupled/geometric_run/saddle_aligned.xyz | all |
| cope_full | gradients_bohr | 04_reference_optimizations/cope_full, job 6233043 | 04_reference_optimizations/cope_full/controller_6233043.out | 47–659 |
| cope_full | log_*, converged | 04_reference_optimizations/cope_full, job 6233043 | 04_reference_optimizations/cope_full/geometric_run/geometric_opt.log | 998–1191 |
| cope_full | symbols, frames, energies | 04_reference_optimizations/cope_full, job 6233043 | 04_reference_optimizations/cope_full/geometric_run/trajectory_target_energies.xyz | all |
| cope_full | H0_bohr | 04_reference_optimizations/cope_full, job 6233043 | 04_reference_optimizations/cope_full/geometric_run/initial_hessian_cart_bohr.txt | all |
| cope_full | H_final_bohr | 04_reference_optimizations/cope_full, job 6233043 | 04_reference_optimizations/cope_full/geometric_run/final_bofill_hessian_cart.txt | all |
| cope_full_uncapped | gradients_bohr | 04_reference_optimizations/cope_full, job 6085740 | 04_reference_optimizations/cope_full/controller_6085740.out | 38–3038 |
| cope_full_uncapped | log_*, converged | 04_reference_optimizations/cope_full, job 6085740 | 04_reference_optimizations/cope_full/geometric_run/geometric_opt_2.log | 998–1285 |
| cope_full_first_segment | frames | Cope reference, job 5991003 | 04_reference_optimizations/cope_full/geometric_run/archive_prescreen_20260908_164449/trajectory_target_energies.xyz | all |
| cyclobutene_b3lyp_d5 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_b3lyp_d5 | 03_trs_optimizations/cyclobutene_b3lyp_d5/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_b3lyp_d5 | start | 03_trs_optimizations/cyclobutene_b3lyp_d5 | 03_trs_optimizations/cyclobutene_b3lyp_d5/saddle_dft_aligned.xyz | all |
| cyclobutene_b3lyp_d5 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_b3lyp_d5 | 03_trs_optimizations/cyclobutene_b3lyp_d5/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_b3lyp_d5 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_b3lyp_d5 | 03_trs_optimizations/cyclobutene_b3lyp_d5/trs_opt/trs_opt_result.npz | all |
| cyclobutene_b3lyp_d9 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_b3lyp_d9 | 03_trs_optimizations/cyclobutene_b3lyp_d9/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_b3lyp_d9 | start | 03_trs_optimizations/cyclobutene_b3lyp_d9 | 03_trs_optimizations/cyclobutene_b3lyp_d9/saddle_dft_aligned.xyz | all |
| cyclobutene_b3lyp_d9 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_b3lyp_d9 | 03_trs_optimizations/cyclobutene_b3lyp_d9/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_b3lyp_d9 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_b3lyp_d9 | 03_trs_optimizations/cyclobutene_b3lyp_d9/trs_opt/trs_opt_result.npz | all |
| cyclobutene_b3lyp_d15 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_b3lyp_d15 | 03_trs_optimizations/cyclobutene_b3lyp_d15/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_b3lyp_d15 | start | 03_trs_optimizations/cyclobutene_b3lyp_d15 | 03_trs_optimizations/cyclobutene_b3lyp_d15/saddle_dft_aligned.xyz | all |
| cyclobutene_b3lyp_d15 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_b3lyp_d15 | 03_trs_optimizations/cyclobutene_b3lyp_d15/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_b3lyp_d15 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_b3lyp_d15 | 03_trs_optimizations/cyclobutene_b3lyp_d15/trs_opt/trs_opt_result.npz | all |
| cyclobutene_casscf_d6 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_casscf_d6 | 03_trs_optimizations/cyclobutene_casscf_d6/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_casscf_d6 | start | 03_trs_optimizations/cyclobutene_casscf_d6 | 03_trs_optimizations/cyclobutene_casscf_d6/saddle_dft_aligned.xyz | all |
| cyclobutene_casscf_d6 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_casscf_d6 | 03_trs_optimizations/cyclobutene_casscf_d6/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_casscf_d6 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_casscf_d6 | 03_trs_optimizations/cyclobutene_casscf_d6/trs_opt/trs_opt_result.npz | all |
| cyclobutene_casscf_d11 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_casscf_d11 | 03_trs_optimizations/cyclobutene_casscf_d11/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_casscf_d11 | start | 03_trs_optimizations/cyclobutene_casscf_d11 | 03_trs_optimizations/cyclobutene_casscf_d11/saddle_dft_aligned.xyz | all |
| cyclobutene_casscf_d11 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_casscf_d11 | 03_trs_optimizations/cyclobutene_casscf_d11/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_casscf_d11 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_casscf_d11 | 03_trs_optimizations/cyclobutene_casscf_d11/trs_opt/trs_opt_result.npz | all |
| cyclobutene_casscf_d17 | W, curvatures, H0_reduced | 03_trs_optimizations/cyclobutene_casscf_d17 | 03_trs_optimizations/cyclobutene_casscf_d17/hessian_dft.npz, network_parameters.npz | all |
| cyclobutene_casscf_d17 | start | 03_trs_optimizations/cyclobutene_casscf_d17 | 03_trs_optimizations/cyclobutene_casscf_d17/saddle_dft_aligned.xyz | all |
| cyclobutene_casscf_d17 | c, trust, energies, accepted, grad_*_last | 03_trs_optimizations/cyclobutene_casscf_d17 | 03_trs_optimizations/cyclobutene_casscf_d17/trs_opt/trs_opt_stats.csv | all |
| cyclobutene_casscf_d17 | g_final, grad_norms, H_final, eigvals_final, n_single_points | 03_trs_optimizations/cyclobutene_casscf_d17 | 03_trs_optimizations/cyclobutene_casscf_d17/trs_opt/trs_opt_result.npz | all |
| gradient_check | energies, hf, pairs | Cope full-space gradient check, job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/iter_0000/sp_*/sp.out | all |
| gradient_check | W, curvatures, g_dir, E_center, g_rms, g_max, deltas_* | job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/gradcheck_result.npz, gradcheck_result.json | all |
| gradient_check | sp_0000.inp (title line renamed) | job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/iter_0000/sp_0000/sp.inp | all |
| gradient_check | sp_0001.inp (title line renamed) | job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/iter_0000/sp_0001/sp.inp | all |
| gradient_check | sp_0144.inp (title line renamed) | job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/iter_0000/sp_0144/sp.inp | all |
| gradient_check | sp_0001_excerpt.out | job 5630620 | 05_diagnostics/cope_full_gradient_check/geometric_run/iter_0000/sp_0001/sp.out | result lines ('!'), pair counts, and termination line |
| cope_d13_stencils | energies, hf, pairs | 03_trs_optimizations/cope_d13, job 11376584 | 05_diagnostics/finite_difference_energies/cope_energies.jsonl.gz | all |
| surrogates/cyclobutene_b3lyp | TS, Hessian, IRC | surrogate calculation | 02_surrogate_pathways/cyclobutene_b3lyp/ | all |
| surrogates/cyclobutene_cas_4_4 | TS, Hessian, IRC | surrogate calculation | 02_surrogate_pathways/cyclobutene_casscf44/ | all |
| surrogates/claisen | TS, Hessian, IRC | surrogate calculation | 02_surrogate_pathways/claisen_b3lyp/ | all |
| surrogates/cope | TS, Hessian, IRC | surrogate calculation | 02_surrogate_pathways/cope_1phenyl_b3lyp/ | all |
