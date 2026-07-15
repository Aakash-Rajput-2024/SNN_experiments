# SHD (Spiking Heidelberg Digits) — results (n = 3 seeds)

20-class spoken digits, short sequences. The multi-timescale models (`mts_conv`, `mts_seldmp`) lead on the mean, but every model's error bars overlap the baseline — **no significant win at n = 3**.

Metric = **final-epoch full-test accuracy** (reproducible from saved weights); mean ± std over seeds. Δ and the two-sided paired t-test are vs. the `dmp_snn` baseline. `Best` = peak test accuracy seen during training (optimistic; weights not saved).

| Model | Final acc % | Δ vs base | paired-t p | Best % | Params | SynOps ×10⁶ | Spikes/1e3 |
|-------|:-----------:|:---------:|:----------:|:------:|:------:|:-----------:|:----------:|
| mts_conv | 83.91 ± 1.50 | +4.55 | 0.29 | 86.63 | 117,138 | 2.29 | 10.9 |
| mts_seldmp | 81.80 ± 2.10 | +2.44 | 0.24 | 85.59 | 117,518 | 2.42 | 11.4 |
| dmp_tri_sel | 80.20 ± 2.86 | +0.84 | 0.85 | 82.55 | 116,430 | 2.27 | 10.8 |
| sel_conv | 80.06 ± 0.96 | +0.71 | 0.84 | 81.11 | 114,576 | 1.99 | 10.3 |
| dmp_conv | 79.42 ± 1.89 | +0.06 | 0.98 | 81.27 | 113,746 | 1.89 | 10.0 |
| **dmp_snn** | 79.36 ± 3.39 | — | — (baseline) | 82.35 | 112,466 | 1.82 | 9.9 |
| dmp_conv_tri | 78.64 ± 1.01 | -0.72 | 0.81 | 81.65 | 116,880 | 2.24 | 10.3 |
| selective_dmp | 77.47 ± 8.06 | -1.88 | 0.83 | 78.24 | 113,296 | 1.91 | 9.8 |

✱ = significant at α = 0.05.

## Figures

The audio figures show SHD and SSC side by side:

- [Accuracy bars (±std)](../audio/accuracy_bars.png)
- [Convergence curves](../audio/convergence.png)
- [Energy–accuracy Pareto](../audio/energy_pareto.png)
- [Accuracy vs params](../audio/params_accuracy.png)

Full write-up with narrative and caveats: [`../audio_eval_report.html`](../audio_eval_report.html).
Raw per-seed numbers: [`../audio/evaluation_audio.csv`](../audio/evaluation_audio.csv), [`../audio/audio_paired.csv`](../audio/audio_paired.csv).
