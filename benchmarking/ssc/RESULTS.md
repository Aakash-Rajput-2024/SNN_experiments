# SSC (Spiking Speech Commands) — results (n = 3 seeds)

35-class keyword spotting over 250 time-steps — the harder, longer-context task. Selectivity (`dmp_tri_sel`, `selective_dmp`) leads but not significantly; the **causal-conv models collapse, significantly so** (`dmp_conv`, `dmp_conv_tri` at p < 0.05).

Metric = **final-epoch full-test accuracy** (reproducible from saved weights); mean ± std over seeds. Δ and the two-sided paired t-test are vs. the `dmp_snn` baseline. `Best` = peak test accuracy seen during training (optimistic; weights not saved).

| Model | Final acc % | Δ vs base | paired-t p | Best % | Params | SynOps ×10⁶ | Spikes/1e3 |
|-------|:-----------:|:---------:|:----------:|:------:|:------:|:-----------:|:----------:|
| dmp_tri_sel | 57.11 ± 5.77 | +4.23 | 0.65 | 58.58 | 120,413 | 4.75 | 9.2 |
| selective_dmp | 55.29 ± 5.90 | +2.40 | 0.19 | 55.71 | 115,231 | 3.40 | 9.1 |
| **dmp_snn** | 52.89 ± 6.26 | — | — (baseline) | 53.81 | 114,401 | 2.72 | 5.5 |
| mts_seldmp | 51.79 ± 3.39 | -1.10 | 0.83 | 52.10 | 121,501 | 5.27 | 11.2 |
| sel_conv | 35.07 ± 10.54 | -17.82 | 0.07 | 37.86 | 116,511 | 4.32 | 13.9 |
| mts_conv | 34.72 ± 0.40 | -18.17 | 0.06 | 35.83 | 121,121 | 5.44 | 13.7 |
| dmp_conv | 27.09 ± 5.74 | -25.79 | **0.038** ✱ | 31.17 | 115,681 | 4.10 | 14.2 |
| dmp_conv_tri | 26.58 ± 0.54 | -26.31 | **0.028** ✱ | 30.50 | 120,863 | 5.44 | 13.7 |

✱ = significant at α = 0.05.

## Figures

The audio figures show SHD and SSC side by side:

- [Accuracy bars (±std)](../audio/accuracy_bars.png)
- [Convergence curves](../audio/convergence.png)
- [Energy–accuracy Pareto](../audio/energy_pareto.png)
- [Accuracy vs params](../audio/params_accuracy.png)

Full write-up with narrative and caveats: [`../audio_eval_report.html`](../audio_eval_report.html).
Raw per-seed numbers: [`../audio/evaluation_audio.csv`](../audio/evaluation_audio.csv), [`../audio/audio_paired.csv`](../audio/audio_paired.csv).
