#!/usr/bin/env python
"""Assemble the self-contained HTML evaluation report from the audio CSVs +
base64-embedded figures. No external assets (CSP-safe). Run from anywhere:

    python benchmarks/build_report.py

Reads benchmarks/results/{audio_summary,evaluation_master}.csv and the PNGs in
benchmarks/results/figures_audio/, writes benchmarking/audio_eval_report.html.
"""
import base64
import pathlib
import pandas as pd

REPO = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "benchmarks/results/figures_audio"
OUT = REPO / "benchmarking/audio_eval_report.html"

summary = pd.read_csv(REPO / "benchmarks/results/audio_summary.csv")
master = pd.read_csv(REPO / "benchmarks/results/evaluation_master.csv")

ORDER = ["dmp_snn", "selective_dmp", "sel_conv", "dmp_conv", "dmp_conv_tri",
         "dmp_tri_sel", "mts_seldmp", "mts_conv"]
FAMILY = {  # short human tag for each model
    "dmp_snn": "baseline (dual-memory)",
    "selective_dmp": "+ input selectivity",
    "sel_conv": "+ selectivity + conv",
    "dmp_conv": "+ causal conv",
    "dmp_conv_tri": "+ conv + tri-scale",
    "dmp_tri_sel": "+ tri-scale + selectivity",
    "mts_seldmp": "multi-timescale + selectivity",
    "mts_conv": "multi-timescale + conv",
}


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def acc_cell(r):
    lo, hi = r["acc_final_min"], r["acc_final_max"]
    return (f'<span class="num big">{r["acc_final_mean"]:.2f}</span>'
            f'<span class="pm">±{r["acc_final_std"]:.2f}</span>'
            f'<span class="range">{lo:.1f}–{hi:.1f}</span>')


def delta_chip(r, is_base):
    if is_base:
        return '<span class="tag base">baseline</span>'
    d = r["delta_final_vs_baseline"]
    cls = "up" if d > 0 else "down"
    arw = "▲" if d > 0 else "▼"
    return f'<span class="chip {cls}">{arw} {d:+.2f}</span>'


def sig_badge(r, is_base):
    if is_base:
        return '<span class="badge muted">—</span>'
    p = str(r["p_value_paired_t"])
    if p.startswith("n/a"):
        return '<span class="badge n2" title="fewer than 3 seeds — no significance test">n &lt; 3</span>'
    try:
        pv = float(p)
    except ValueError:
        return f'<span class="badge muted">{esc(p)}</span>'
    if pv < 0.05:
        d = r["delta_final_vs_baseline"]
        cls, arw = ("sig", "↑") if d > 0 else ("sigbad", "↓")
        kind = "significant gain" if d > 0 else "significant regression"
        return f'<span class="badge {cls}" title="{kind} at α=0.05">p = {pv:.3f} · sig {arw}</span>'
    return f'<span class="badge ns" title="not significant at α=0.05">n.s. · p = {pv:.2f}</span>'


def rows_for(ds):
    sub = summary[summary["dataset"] == ds].set_index("model")
    out = []
    top = sub["acc_final_mean"].idxmax()
    for m in ORDER:
        if m not in sub.index:
            continue
        r = sub.loc[m]
        is_base = (m == "dmp_snn")
        cls = "row"
        if is_base:
            cls += " baseline-row"
        if m == top:
            cls += " top-row"
        win = ' <span class="star" title="highest mean accuracy">best mean</span>' if m == top else ""
        out.append(f"""
        <tr class="{cls}">
          <th scope="row"><span class="mname">{esc(m)}</span>{win}
              <span class="fam">{esc(FAMILY.get(m, ''))}</span></th>
          <td class="c">{acc_cell(r)}</td>
          <td class="c">{delta_chip(r, is_base)}</td>
          <td class="c">{sig_badge(r, is_base)}</td>
          <td class="c num">{r["acc_best_mean"]:.2f}</td>
          <td class="c num">{int(r["params_trainable"]):,}</td>
          <td class="c num">{r["syn_ops"]/1e6:.2f}</td>
          <td class="c num">{r["mean_spikes"]/1e3:.1f}k</td>
        </tr>""")
    return "".join(out)


def mnist_rows():
    m = master[master["model"].isin(ORDER) & master["dataset"].isin(["smnist", "psmnist"])].copy()
    m["seed"] = m["seed"].astype(str)
    m = m.sort_values("epochs", ascending=False).drop_duplicates(["model", "dataset"])
    piv = {}
    for _, r in m.iterrows():
        piv.setdefault(r["model"], {})[r["dataset"]] = (r["accuracy"] * 100, int(r["epochs"]))
    out = []
    for mm in ORDER:
        d = piv.get(mm, {})
        def cell(ds):
            if ds not in d:
                return '<td class="c num faint">—</td>'
            a, e = d[ds]
            return f'<td class="c num">{a:.2f}<span class="ep">e{e}</span></td>'
        base = (mm == "dmp_snn")
        out.append(f'<tr class="{"baseline-row" if base else ""}">'
                   f'<th scope="row"><span class="mname sm">{esc(mm)}</span></th>'
                   f'{cell("smnist")}{cell("psmnist")}</tr>')
    return "".join(out)


def b64(name):
    raw = (FIG_DIR / f"{name}.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


HTML = r"""<title>DMP-SNN on Event Audio — Multi-seed Evaluation</title>
<style>
  :root{
    --ground:#F4F6F9; --paper:#FFFFFF; --ink:#191B22; --ink-soft:#4B5162; --faint:#828a9e;
    --hairline:#E3E6ED; --hairline-2:#EEF0F5;
    --accent:#4B46C4; --accent-soft:#ECEBFA; --accent-line:#D9D7F6;
    --good:#1C8C4E; --good-soft:#E4F3EA; --bad:#C13B5A; --bad-soft:#F8E5EA;
    --warn:#9A6B12;
    --serif:"Iowan Old Style","Palatino Linotype",Palatino,Charter,Georgia,"Times New Roman",serif;
    --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
    --mono:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;
    --measure:72ch; --wide:1040px;
  }
  @media (prefers-color-scheme:dark){
    :root{
      --ground:#0F1118; --paper:#191C25; --ink:#E9EAF1; --ink-soft:#AAB0C1; --faint:#6f7688;
      --hairline:#2A2E3A; --hairline-2:#222633;
      --accent:#8E88F2; --accent-soft:#20223a; --accent-line:#33356a;
      --good:#4FB56E; --good-soft:#152a1d; --bad:#E5687F; --bad-soft:#301820;
      --warn:#D8A24A;
    }
  }
  :root[data-theme="light"]{
    --ground:#F4F6F9; --paper:#FFFFFF; --ink:#191B22; --ink-soft:#4B5162; --faint:#828a9e;
    --hairline:#E3E6ED; --hairline-2:#EEF0F5;
    --accent:#4B46C4; --accent-soft:#ECEBFA; --accent-line:#D9D7F6;
    --good:#1C8C4E; --good-soft:#E4F3EA; --bad:#C13B5A; --bad-soft:#F8E5EA; --warn:#9A6B12;
  }
  :root[data-theme="dark"]{
    --ground:#0F1118; --paper:#191C25; --ink:#E9EAF1; --ink-soft:#AAB0C1; --faint:#6f7688;
    --hairline:#2A2E3A; --hairline-2:#222633;
    --accent:#8E88F2; --accent-soft:#20223a; --accent-line:#33356a;
    --good:#4FB56E; --good-soft:#152a1d; --bad:#E5687F; --bad-soft:#301820; --warn:#D8A24A;
  }

  *{box-sizing:border-box;}
  body{margin:0;background:var(--ground);color:var(--ink);font-family:var(--sans);
       line-height:1.6;-webkit-font-smoothing:antialiased;}
  .wrap{max-width:var(--wide);margin:0 auto;padding:clamp(1.2rem,4vw,3.2rem) clamp(1rem,4vw,2.4rem) 5rem;}
  .col{max-width:var(--measure);}
  a{color:var(--accent);}
  h1,h2,h3{font-family:var(--serif);font-weight:600;text-wrap:balance;line-height:1.18;margin:0;}
  p{margin:0;}

  /* ---- header ---- */
  header{border-bottom:1px solid var(--hairline);padding-bottom:2rem;margin-bottom:2.4rem;}
  .eyebrow{font-family:var(--mono);font-size:.72rem;letter-spacing:.18em;text-transform:uppercase;
           color:var(--accent);margin-bottom:1.1rem;}
  h1{font-size:clamp(1.9rem,4.4vw,2.9rem);letter-spacing:-.01em;}
  .deck{font-size:clamp(1.02rem,2vw,1.18rem);color:var(--ink-soft);margin-top:1rem;max-width:64ch;}
  .meta{display:flex;flex-wrap:wrap;gap:.5rem 1.6rem;margin-top:1.6rem;font-family:var(--mono);
        font-size:.76rem;color:var(--faint);}
  .meta b{color:var(--ink-soft);font-weight:600;}

  /* ---- section scaffolding ---- */
  section{margin-top:3.2rem;}
  .kicker{font-family:var(--mono);font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;
          color:var(--faint);display:flex;align-items:center;gap:.7rem;margin-bottom:1rem;}
  .kicker::after{content:"";flex:1;height:1px;background:var(--hairline);}
  h2{font-size:clamp(1.35rem,2.6vw,1.7rem);}
  h2 + .lede{color:var(--ink-soft);margin-top:.7rem;max-width:70ch;}
  h3{font-size:1.05rem;margin-top:1.6rem;}

  /* ---- verdict-at-a-glance ---- */
  .glance{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1px;
          background:var(--hairline);border:1px solid var(--hairline);border-radius:12px;overflow:hidden;
          margin-top:1.4rem;}
  .gcard{background:var(--paper);padding:1.4rem 1.4rem 1.5rem;}
  .gcard .lab{font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;
              color:var(--faint);margin-bottom:.6rem;}
  .gcard .hd{font-family:var(--serif);font-size:1.42rem;font-weight:600;letter-spacing:-.01em;
             display:flex;align-items:baseline;gap:.4rem;}
  .gcard .sub{color:var(--ink-soft);font-size:.9rem;margin-top:.5rem;}
  .gcard.good .hd{color:var(--good);} .gcard.bad .hd{color:var(--bad);} .gcard.warn .hd{color:var(--warn);}

  /* ---- tables ---- */
  .tablewrap{overflow-x:auto;border:1px solid var(--hairline);border-radius:12px;background:var(--paper);
             margin-top:1.3rem;}
  table{border-collapse:collapse;width:100%;min-width:720px;font-size:.86rem;}
  caption{text-align:left;padding:1rem 1.1rem .2rem;color:var(--faint);font-family:var(--mono);
          font-size:.74rem;letter-spacing:.03em;}
  thead th{font-family:var(--mono);font-weight:600;font-size:.68rem;letter-spacing:.06em;
           text-transform:uppercase;color:var(--faint);text-align:right;padding:.75rem .8rem;
           border-bottom:1px solid var(--hairline);white-space:nowrap;vertical-align:bottom;}
  thead th:first-child{text-align:left;}
  tbody th{text-align:left;font-weight:600;padding:.7rem .8rem;vertical-align:baseline;}
  tbody td{padding:.7rem .8rem;border-top:1px solid var(--hairline-2);}
  .c{text-align:right;white-space:nowrap;}
  .num{font-family:var(--mono);font-variant-numeric:tabular-nums;}
  .mname{font-family:var(--mono);font-size:.9rem;font-weight:600;color:var(--ink);}
  .mname.sm{font-size:.82rem;}
  .fam{display:block;font-family:var(--sans);font-weight:400;font-size:.72rem;color:var(--faint);
       margin-top:.15rem;}
  .num.big{font-size:1.02rem;font-weight:600;}
  .pm{color:var(--faint);font-family:var(--mono);font-size:.8rem;margin-left:.35rem;}
  .range{display:block;font-family:var(--mono);font-size:.68rem;color:var(--faint);margin-top:.1rem;}
  .baseline-row{background:var(--accent-soft);}
  .baseline-row th, .baseline-row td{border-top-color:var(--accent-line);}
  .top-row .mname{color:var(--accent);}
  tbody tr:hover{background:color-mix(in srgb,var(--accent-soft) 55%,transparent);}

  .chip{font-family:var(--mono);font-size:.78rem;font-weight:600;padding:.15rem .5rem;border-radius:6px;
        white-space:nowrap;font-variant-numeric:tabular-nums;}
  .chip.up{color:var(--good);background:var(--good-soft);}
  .chip.down{color:var(--bad);background:var(--bad-soft);}
  .tag{font-family:var(--mono);font-size:.68rem;letter-spacing:.05em;text-transform:uppercase;
       color:var(--accent);background:transparent;border:1px solid var(--accent-line);
       padding:.12rem .45rem;border-radius:5px;}
  .badge{font-family:var(--mono);font-size:.7rem;padding:.15rem .48rem;border-radius:5px;white-space:nowrap;}
  .badge.sig{color:var(--good);background:var(--good-soft);}
  .badge.sigbad{color:var(--bad);background:var(--bad-soft);}
  .badge.ns{color:var(--warn);background:color-mix(in srgb,var(--warn) 14%,transparent);}
  .badge.n2{color:var(--ink-soft);background:var(--hairline-2);}
  .badge.muted{color:var(--faint);}
  .star{font-family:var(--mono);font-size:.62rem;letter-spacing:.06em;text-transform:uppercase;
        color:var(--accent);border:1px solid var(--accent-line);border-radius:5px;padding:.05rem .35rem;
        margin-left:.4rem;vertical-align:middle;}
  .ep{font-size:.66rem;color:var(--faint);margin-left:.3rem;}

  /* ---- figures ---- */
  figure{margin:1.6rem 0 0;border:1px solid var(--hairline);border-radius:12px;background:var(--paper);
         overflow:hidden;}
  .figbody{overflow-x:auto;padding:1rem;}
  figure img{display:block;width:100%;height:auto;max-width:100%;}
  figcaption{padding:.5rem 1.1rem 1.1rem;color:var(--ink-soft);font-size:.85rem;border-top:1px solid var(--hairline-2);
             padding-top:.9rem;}
  figcaption b{font-family:var(--mono);font-size:.72rem;letter-spacing:.04em;text-transform:uppercase;
               color:var(--accent);display:block;margin-bottom:.3rem;}

  /* ---- prose blocks ---- */
  .prose p{margin-top:1rem;max-width:var(--measure);}
  .prose p:first-child{margin-top:0;}
  ul.clean{list-style:none;padding:0;margin:1.1rem 0 0;display:flex;flex-direction:column;gap:.75rem;
           max-width:var(--measure);}
  ul.clean li{padding-left:1.5rem;position:relative;color:var(--ink-soft);}
  ul.clean li::before{content:"";position:absolute;left:0;top:.6em;width:.5rem;height:.5rem;
                      border-radius:2px;background:var(--accent);}
  ul.clean li b{color:var(--ink);}
  ul.clean.gap li::before{background:var(--bad);}
  ul.clean.step{counter-reset:s;}
  ul.clean.step li{padding-left:2rem;}
  ul.clean.step li::before{content:counter(s);counter-increment:s;background:none;color:var(--accent);
        font-family:var(--mono);font-weight:700;font-size:.85rem;top:.05em;left:0;width:auto;height:auto;}

  .callout{border:1px solid var(--hairline);border-left:3px solid var(--accent);background:var(--paper);
           border-radius:10px;padding:1.2rem 1.3rem;margin-top:1.4rem;max-width:var(--measure);}
  .callout .lab{font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;text-transform:uppercase;
                color:var(--accent);margin-bottom:.5rem;}
  .callout.warn{border-left-color:var(--warn);}
  .callout.warn .lab{color:var(--warn);}

  .verdict{background:var(--paper);border:1px solid var(--hairline);border-radius:14px;
           padding:clamp(1.4rem,3vw,2.2rem);margin-top:1.4rem;}
  .verdict .stamp{display:inline-flex;align-items:center;gap:.5rem;font-family:var(--mono);
        font-size:.74rem;letter-spacing:.08em;text-transform:uppercase;color:var(--warn);
        border:1px solid color-mix(in srgb,var(--warn) 40%,transparent);border-radius:20px;
        padding:.3rem .8rem;margin-bottom:1.1rem;}
  .verdict .stamp::before{content:"";width:.5rem;height:.5rem;border-radius:50%;background:var(--warn);}

  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:1.4rem;margin-top:1.2rem;}
  @media(max-width:640px){.grid2{grid-template-columns:1fr;}}
  .panel{background:var(--paper);border:1px solid var(--hairline);border-radius:12px;padding:1.3rem;}
  .panel h3{margin-top:0;}

  footer{margin-top:4rem;padding-top:1.6rem;border-top:1px solid var(--hairline);color:var(--faint);
         font-size:.82rem;}
  footer code{font-family:var(--mono);font-size:.78rem;background:var(--hairline-2);padding:.1rem .4rem;
              border-radius:4px;color:var(--ink-soft);}
  .foothead{font-family:var(--mono);font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;
            color:var(--ink-soft);margin-bottom:.7rem;}
  .repro{display:flex;flex-direction:column;gap:.4rem;margin:.6rem 0 0;}
  .repro code{display:block;overflow-x:auto;white-space:pre;padding:.5rem .7rem;}
  @media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;}}
</style>

<div class="wrap">
  <header>
    <div class="eyebrow">Multi-seed evaluation · Event-based audio · SHD / SSC</div>
    <h1>Does the multi-timescale DMP family beat the dual-memory baseline on event audio?</h1>
    <p class="deck">An honest read of eight spiking models across three seeds on both tasks. No model
      shows a statistically significant accuracy <em>win</em> on either task — but the causal-convolution
      branch shows a statistically significant <em>loss</em> on the harder task. The one robust result here
      is a negative one.</p>
    <div class="meta">
      <span><b>8</b> models</span>
      <span><b>SHD</b> n = 3 seeds</span>
      <span><b>SSC</b> n = 3 seeds</span>
      <span><b>25</b> epochs each</span>
      <span>metric: <b>final-epoch full-test acc</b></span>
      <span>device <b>Apple MPS</b></span>
      <span>2026-07-15</span>
    </div>
  </header>

  <!-- GLANCE -->
  <section style="margin-top:0">
    <div class="kicker">Verdict at a glance</div>
    <div class="glance">
      <div class="gcard warn">
        <div class="lab">SHD · best new model</div>
        <div class="hd">+4.55&nbsp;pts <span style="font-size:.9rem;color:var(--ink-soft)">mts_conv</span></div>
        <div class="sub">Higher mean than <code>dmp_snn</code>, but <b>not significant</b> (paired t, p = 0.29;
          error bars overlap at n = 3).</div>
      </div>
      <div class="gcard good">
        <div class="lab">SSC · what leads</div>
        <div class="hd">selectivity</div>
        <div class="sub"><code>dmp_tri_sel</code> / <code>selective_dmp</code> edge the baseline (+4.2 / +2.4)
          but <b>not significantly</b> (p = 0.65 / 0.19). The selective path — not conv — is where any
          SSC gain would come from.</div>
      </div>
      <div class="gcard bad">
        <div class="lab">SSC · the significant result</div>
        <div class="hd">−18 to −30 <span style="font-size:.9rem;color:var(--ink-soft)">conv branch</span></div>
        <div class="sub">Every causal-conv model collapses on SSC. Two clear <b>p &lt; 0.05</b>
          (<code>dmp_conv</code>, <code>dmp_conv_tri</code>); the others marginal. The only significant
          effect in the study — and it's a <b>negative</b>.</div>
      </div>
    </div>
  </section>

  <!-- SHD TABLE -->
  <section>
    <div class="kicker">Results · Table 1a</div>
    <h2>SHD — Spiking Heidelberg Digits</h2>
    <p class="lede">20-class spoken digits, ~1 k train samples. Short sequences; three seeds complete.
      Ranked by mean final-epoch test accuracy.</p>
    <div class="tablewrap">
      <table>
        <caption>Final-epoch full-test accuracy (reproducible from saved weights) · mean ± std over 3 seeds.
          Δ and paired t-test are vs. the dmp_snn baseline.</caption>
        <thead>
          <tr><th>Model</th><th>Final acc % (min–max)</th><th>Δ vs base</th><th>Significance</th>
              <th>Best* %</th><th>Params</th><th>SynOps ×10⁶</th><th>Spikes</th></tr>
        </thead>
        <tbody><!--SHD_ROWS--></tbody>
      </table>
    </div>
    <p class="lede" style="font-size:.82rem;margin-top:.7rem">*<b>Best</b> = peak test accuracy seen
      during training. Those weights were <b>not</b> saved, so Best is an optimistic upper bound, not a
      reproducible number — the headline column is final-epoch accuracy.</p>
  </section>

  <!-- SSC TABLE -->
  <section>
    <div class="kicker">Results · Table 1b</div>
    <h2>SSC — Spiking Speech Commands</h2>
    <p class="lede">35-class keyword spotting, ~75 k samples over 250 time-steps — the longer-context,
      harder task. Three seeds complete, so every row carries a paired t-test vs. the baseline.</p>
    <div class="tablewrap">
      <table>
        <caption>Final-epoch full-test accuracy · mean ± std over 3 seeds. Δ and paired t-test are vs. the dmp_snn baseline.</caption>
        <thead>
          <tr><th>Model</th><th>Final acc % (min–max)</th><th>Δ vs base</th><th>Significance</th>
              <th>Best* %</th><th>Params</th><th>SynOps ×10⁶</th><th>Spikes</th></tr>
        </thead>
        <tbody><!--SSC_ROWS--></tbody>
      </table>
    </div>
  </section>

  <!-- FIGURES -->
  <section>
    <div class="kicker">Figures</div>
    <h2>What the numbers look like</h2>
    <figure>
      <div class="figbody"><img alt="Bar chart of final-epoch accuracy with standard-deviation error bars for eight models on SHD and SSC" src="__ACC__"></div>
      <figcaption><b>Fig 1 · Accuracy across seeds</b>On SHD (left) the error bars of every model
        overlap the baseline — the +4.6 pt lead of mts_conv is inside the seed noise. On SSC (right) the
        conv-family bars drop far below the baseline line, while selectivity models sit just above it.</figcaption>
    </figure>
    <figure>
      <div class="figbody"><img alt="Seed-averaged validation accuracy versus epoch for eight models on SHD and SSC" src="__CONV__"></div>
      <figcaption><b>Fig 2 · Convergence</b>SHD curves converge into one indistinguishable band. SSC
        separates cleanly into three tiers: selectivity (~55%), baseline / mts_seldmp (~50–53%), and the
        collapsed conv models (~25–35%). The gap is structural, not a late-training wobble.</figcaption>
    </figure>
    <div class="grid2">
      <figure>
        <div class="figbody"><img alt="Accuracy versus SynOps energy proxy with Pareto frontier" src="__PARETO__"></div>
        <figcaption><b>Fig 3 · Energy–accuracy</b>On SSC the baseline is Pareto-optimal (cheapest and
          near-best); conv models are strictly dominated — worse accuracy <em>and</em> more SynOps.</figcaption>
      </figure>
      <figure>
        <div class="figbody"><img alt="Accuracy versus trainable parameter count" src="__PARAMS__"></div>
        <figcaption><b>Fig 4 · Accuracy vs params</b>The extra 3–8% parameters the new branches add buy
          nothing significant on SHD, and are net-negative on SSC.</figcaption>
      </figure>
    </div>
  </section>

  <!-- STATS REALITY -->
  <section>
    <div class="kicker">Statistical reality</div>
    <h2>Why the SHD lead isn't a claim yet</h2>
    <div class="prose">
      <p>The strongest-looking result is mts_conv on SHD: <b>83.9%</b> vs the baseline's <b>79.4%</b>, a
        +4.6 pt mean gain. But SHD accuracy is <em>noisy</em> across seeds — the baseline itself spans
        74.7–82.8% (±3.4), and <code>selective_dmp</code> swings ±8.1 because of a seed-2 collapse to 66%.
        A paired t-test over the three seeds returns <b>p = 0.29</b>: the gain sits well inside the
        variance. No model on either task clears p &lt; 0.05 for an accuracy <em>gain</em>.</p>
      <p>SSC now has three seeds too, and it tells a two-sided story. The apparent selectivity gains —
        <code>dmp_tri_sel</code> +4.2, <code>selective_dmp</code> +2.4 — are <b>not significant</b>
        (p = 0.65, 0.19); the seeds are simply too spread (±5.8, ±5.9). The conv-branch <em>collapse</em>,
        by contrast, is real: <code>dmp_conv</code> (−25.8, <b>p = 0.038</b>) and <code>dmp_conv_tri</code>
        (−26.3, <b>p = 0.028</b>) clear significance, with <code>sel_conv</code> and <code>mts_conv</code>
        marginal (p ≈ 0.06–0.07). The only significant effect in the whole study is this negative.</p>
    </div>
    <div class="callout warn">
      <div class="lab">The honest headline</div>
      On the data in hand, the multi-timescale models are <b>promising but unproven</b> on SHD and
      <b>not competitive</b> on SSC once the conv branch is involved. The only statistically significant
      finding is a negative one: causal convolution significantly degrades accuracy on long sequences.
    </div>
  </section>

  <!-- VERDICT -->
  <section>
    <div class="kicker">Publishability</div>
    <h2>What this supports — and what a top venue would still need</h2>
    <div class="verdict">
      <span class="stamp">Not yet a Nature / NMI positive-result story</span>
      <div class="prose">
        <p>A Nature-family venue wants a novel mechanism with a <b>statistically significant</b>,
          preferably energy-neutral, win on a hard task. Today's evidence is a mixed, mostly-within-noise
          picture with a robust negative result. That is real signal for the research direction, but it is
          not the headline a flagship submission is built on. Three claims are honestly defensible right now:</p>
      </div>
      <ul class="clean">
        <li><b>A careful multi-timescale + selectivity study on event audio.</b> mts_conv and mts_seldmp
          are the most promising SHD candidates; selectivity (not convolution) is the lever that helps SSC.</li>
        <li><b>A statistically significant negative / ablation result:</b> causal-conv fast branches degrade
          SSC accuracy by 18–30 points (p &lt; 0.05 for <code>dmp_conv</code> / <code>dmp_conv_tri</code>)
          while costing more SynOps — a clean, publishable finding on its own.</li>
        <li><b>An energy–accuracy characterisation</b> showing the dual-memory baseline is Pareto-optimal
          on the harder task, which sharpens where any new mechanism must actually pay off.</li>
      </ul>
      <h3>To close the gap to a strong venue</h3>
      <ul class="clean step">
        <li>Extend both tasks to <b>n ≥ 5 seeds</b> — SSC variance is wide (±6), so even at n = 3 the
          selectivity gains (+4.2 / +2.4) can't be confirmed.</li>
        <li>Pursue the <b>selectivity path on SSC</b> — <code>dmp_tri_sel</code> / <code>selective_dmp</code>
          lead there; drop or redesign the causal-conv branch for long sequences.</li>
        <li>Add <b>ablations</b> that isolate the medium branch and the selective gate, so any gain is
          attributable to a named mechanism.</li>
        <li>Demonstrate a <b>significant final-accuracy win on at least one hard task</b> with the SynOps
          proxy held or improved — that is the minimum bar the current data doesn't yet meet.</li>
      </ul>
    </div>
  </section>

  <!-- CAVEATS -->
  <section>
    <div class="kicker">Read the numbers correctly</div>
    <h2>Caveats baked into every figure above</h2>
    <ul class="clean gap">
      <li><b>Final vs best accuracy.</b> Checkpoints save only the last epoch's weights, so the reproducible
        number is final-epoch test accuracy. "Best" is a peak whose weights are gone — treat it as an
        optimistic ceiling only.</li>
      <li><b>No held-out validation set.</b> SHD/SSC ship train+test only; "val" during training <em>is</em>
        the test set, so any epoch-picking peeks at test. This is exactly why final-epoch, not best, is the
        honest headline.</li>
      <li><b>Three seeds is the floor, not the ceiling.</b> n = 3 makes a paired test possible, but SSC's
        ±6-point spread means only large effects (the conv collapse) clear significance; small gains need
        more seeds to confirm or rule out.</li>
      <li><b>Energy is a dimensionless proxy.</b> We report SynOps and mean spikes, not Joules — the
        custom-silicon energy of the original paper can't be reproduced in software.</li>
      <li><b>Op-counts are single-batch.</b> Spikes / SynOps / MACs come from one forward pass; accuracy is
        over the full test set.</li>
      <li><b>One machine, one optimiser, paper hyper-parameters.</b> No per-model tuning — this is an
        apples-to-apples reduction test, not a tuned leaderboard.</li>
    </ul>
  </section>

  <!-- MNIST CONTEXT -->
  <section>
    <div class="kicker">Supplementary · context only</div>
    <h2>Where these models stand on sequential MNIST</h2>
    <p class="lede">Single seed, mixed epoch counts — <b>not</b> part of the multi-seed claim. Included only
      to show the audio results aren't contradicted by a saturated vision benchmark, where every model
      clusters near ceiling.</p>
    <div class="tablewrap">
      <table style="min-width:520px">
        <caption>Final-epoch test accuracy %, single seed. "e" = epochs trained (varies).</caption>
        <thead><tr><th>Model</th><th>sMNIST</th><th>psMNIST</th></tr></thead>
        <tbody><!--MNIST_ROWS--></tbody>
      </table>
    </div>
  </section>

  <footer>
    <div class="foothead">Reproducibility</div>
    <p>Every number is regenerated from the saved checkpoints — no retraining. All three seeds of both
      tasks are now complete (25 epochs each).</p>
    <div class="repro">
      <code>python benchmarks/evaluate_all.py --datasets shd ssc --seeds 0 1 2 --out benchmarks/results/evaluation_audio.csv --conv-out benchmarks/results/convergence_audio.csv
python benchmarks/analyze_audio.py     # → audio_summary.csv, audio_paired.csv (paired t-tests)
python benchmarks/plot_audio.py        # → figures_audio/*.png</code>
    </div>
    <p style="margin-top:1rem">DMP-SNN multi-timescale evaluation · generated 2026-07-15 · metric = final-epoch
      full-test accuracy · statistics via scipy.stats.ttest_rel (two-sided, paired).</p>
  </footer>
</div>
"""

html = (HTML
        .replace("<!--SHD_ROWS-->", rows_for("shd"))
        .replace("<!--SSC_ROWS-->", rows_for("ssc"))
        .replace("<!--MNIST_ROWS-->", mnist_rows())
        .replace("__ACC__", b64("accuracy_bars"))
        .replace("__CONV__", b64("convergence"))
        .replace("__PARETO__", b64("energy_pareto"))
        .replace("__PARAMS__", b64("params_accuracy")))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(html)
print(f"wrote {OUT} ({len(html):,} chars)")
