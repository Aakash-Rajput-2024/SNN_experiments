# Architecture — the MTS-DMP family

Every model in this project is the **same DMP-SNN cell** with a different subset of
**four optional branches** switched on. Each branch is *identity at initialization*, so
every model reduces **bit-identically to `dmp_snn`** when freshly built — any measured
difference is attributable to what the branch *learns*, and a trained `dmp_snn`
checkpoint warm-starts any variant with `strict=False`.

![MTS-DMP architecture family](mts_dmp_family.svg)

> If the SVG doesn't render in your viewer, open [`mts_dmp_family.svg`](mts_dmp_family.svg) directly.

---

## The shared backbone (`dmp_snn`)

Two stacked cells, each doing — per time-step `k`, input `x[k]`:

```
u[k]     = ReLU(W_u · x[k])                 # scalar drive to memory
m[·]     = LMU_FFT(u)                        # slow, FROZEN Legendre memory (θ), FFT-parallel
pre[k]   = W_x · x[k]  +  W_m · m[k]         # fast (memoryless) + slow readout
spike[k] = LIF(pre[k])                       # leaky integrate-and-fire (τ = 2.0)
```

Readout: `mean-over-time( dense(spikes) )`. The slow memory is a Legendre/LMU
state-space (HiPPO), kept **frozen** so its long-memory and stable-gradient properties
are preserved. This is the model from Sun et al. (DMP-SNN, *Nature Machine Intelligence* 2026).

The backbone has exactly **two timescales**: a memoryless fast path and a long slow
memory. The four branches below add a third timescale, input-selectivity, local fast
context, and neuron-level adaptation.

---

## The four pluggable branches

| # | Branch | What it changes | Identity-at-init because | Prior art it derives from |
|:-:|--------|-----------------|--------------------------|---------------------------|
| **①** | **Selective slow write** | Gate the memory write: `m = LMU(g·u)`, `g = 2·σ(W_g·x)` — prioritise salient inputs, keep the read frozen ("gate the write, freeze the read"). | `W_g` zeroed ⇒ `g ≡ 1` | Mamba / S6 selectivity (Gu & Dao 2023) on a HiPPO/LMU memory |
| **②** | **Causal conv (fast path)** | Depthwise causal conv over time on `W_x·x` (kernel 4) — a few-step local receptive field. | delta-init (last tap = 1) ⇒ identity | TCN / WaveNet; the short conv inside every Mamba block |
| **③** | **Medium branch** | A *third* pathway: a 2nd, smaller Legendre memory at shorter `θ_mid`, added to `pre`. `parallel` = FFT LMU; `selective` = input-gated sequential scan. | `weight_mid` (and its gate) zeroed | multi-timescale / multi-resolution SSMs & LMU stacks |
| **④** | **Adaptive neuron** | Swap LIF → ALIF: per-neuron adaptive threshold / spike-frequency adaptation. | `γ = 0` ⇒ no adaptation | ALIF / LSNN (Bellec et al. 2018) |

**Timescales are genuinely nested** — fast (memoryless, or ~4-step conv) < medium
(`θ_mid`) < slow (`θ`). Configured per task:

| task | slow `θ` | medium `θ_mid` | `mem_dim` / `mem_dim_mid` |
|------|:--------:|:--------------:|:-------------------------:|
| SHD  | 40  | 10 | 10 / 8  |
| SSC  | 250 | 60 | 10 / 16 |
| (P)S-MNIST | 300 | 40 | 100 / 32 |

> **Novelty, honestly:** none of the four mechanisms is individually new — each maps to
> a known technique (see the table). The contribution is the *conservative recombination*
> into a spiking dual-memory model (frozen-`A` selectivity, all branches identity-at-init)
> and the systematic multi-seed **ablation** of which mechanisms help or hurt on event audio.

---

## The eight models = branch combinations

| Model | backbone | ① sel. write | ② conv | ③ medium | ④ adaptive |
|-------|:--------:|:-----------:|:------:|:--------:|:----------:|
| `dmp_snn` (baseline) | DMP | — | — | — | — |
| `selective_dmp` | DMP | ✓ (scalar, FFT) | — | — | — |
| `sel_conv` | Selective | ✓ | ✓ | — | — |
| `dmp_conv` | DMP | — | ✓ | — | — |
| `dmp_conv_tri` | DMP | — | ✓ | ✓ parallel | — |
| `dmp_tri_sel` | DMP | — | — | ✓ selective | — |
| `mts_seldmp` | Selective | ✓ | — | ✓ selective | ✓ |
| `mts_conv` | DMP | — | ✓ | ✓ parallel | ✓ |

*(Two more variants exist in code but aren't in the audio study: `dmp_ada` = DMP + adaptive
only; `dmp_tri` = DMP + parallel medium only; `mts_dmp` = DMP + parallel medium + adaptive.)*

### Per-model notes

- **`dmp_snn`** — the paper baseline. Fast memoryless + slow frozen Legendre, LIF.
- **`selective_dmp`** — adds ① as a *scalar* gate on the slow write. Because the gate depends
  on the input (not the state), the system stays LTI in the gated drive, so the parallel FFT
  memory is reused verbatim — trains at ~baseline speed.
- **`sel_conv`** — selective slow write + ② conv. A "rescue" test: does a local fast context
  fix selective-DMP's occasionally slow cold start?
- **`dmp_conv`** — baseline + ② conv on the fast path only.
- **`dmp_conv_tri`** — ② conv + ③ parallel medium branch (the two cheap, parallel add-ons).
- **`dmp_tri_sel`** — baseline + ③ *selective* medium branch (input-gated sequential scan at
  `θ_mid`) — where selectivity has a real job (distractor rejection at a middle timescale).
- **`mts_seldmp`** — the richest model: selective slow write + selective medium branch +
  adaptive neuron. "As slow as slow", fully selective, on the selective backbone.
- **`mts_conv`** — the conv-flavoured full hierarchy: conv fast + parallel medium + adaptive.

---

## How this ties to the results

From the multi-seed event-audio evaluation (see [`../benchmarking/`](../benchmarking/)):

- **② conv is the branch that significantly *hurts*** the harder task (SSC): every
  conv-on model collapses, and `dmp_conv` / `dmp_conv_tri` are significant at p < 0.05.
- **① / ③-selective are where the (not-yet-significant) SSC gains come from** —
  `dmp_tri_sel` and `selective_dmp` lead SSC.
- On SHD, the multi-timescale models (`mts_conv`, `mts_seldmp`) have higher mean accuracy
  than the baseline, but the gap is within seed noise (not significant at n = 3).

---

## Where the code lives

| Component | File |
|-----------|------|
| Backbone cell + `dmp_snn` | [`../dmpsnn/models/dmp_snn.py`](../dmpsnn/models/dmp_snn.py) |
| ① selective write | [`../dmpsnn/models/selective_dmp.py`](../dmpsnn/models/selective_dmp.py) |
| ②③④ branches + the 8 models | [`../dmpsnn/models/mts_dmp.py`](../dmpsnn/models/mts_dmp.py) |
| Legendre / selective memory | [`../dmpsnn/core/memory_fft.py`](../dmpsnn/core/memory_fft.py), [`memory_selective.py`](../dmpsnn/core/memory_selective.py) |
| LIF / ALIF neurons | [`../dmpsnn/core/neurons.py`](../dmpsnn/core/neurons.py) |
