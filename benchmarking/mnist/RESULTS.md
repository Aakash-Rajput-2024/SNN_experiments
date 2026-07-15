# Sequential MNIST — results (single seed, context only)

**Not part of the multi-seed claim.** Single seed, mixed epoch counts — included only to show the audio results aren't contradicted by a saturated vision benchmark, where every model clusters near ceiling. Final-epoch test accuracy %; `e` = epochs trained.

| Model | sMNIST | psMNIST |
|-------|:------:|:-------:|
| **dmp_snn** | 98.90 (e50) | 93.50 (e50) |
| selective_dmp | 98.35 (e50) | 91.18 (e25) |
| sel_conv | 98.62 (e25) | 91.64 (e25) |
| dmp_conv | 97.62 (e25) | 91.97 (e25) |
| dmp_conv_tri | 97.61 (e25) | 92.25 (e25) |
| dmp_tri_sel | 98.12 (e25) | 90.60 (e25) |
| mts_seldmp | 98.21 (e25) | 91.95 (e22) |
| mts_conv | — | — |

## Figures

- [Convergence — sMNIST](convergence_smnist.png)
- [Convergence — psMNIST](convergence_psmnist.png)
- [Energy–accuracy Pareto](energy_pareto.png)
- [Accuracy with epoch labels](accuracy_epochs.png)

Source: [`../../benchmarks/results/evaluation_master.csv`](../../benchmarks/results/evaluation_master.csv).
