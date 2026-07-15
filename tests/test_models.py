"""Fast sanity tests — no dataset needed. Run directly or with pytest:

    python tests/test_models.py
    pytest tests/
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from dmpsnn.metrics import count_params  # noqa: E402
from dmpsnn.models import MODEL_REGISTRY, build_model  # noqa: E402

MODELS = ["fsnn", "rsnn", "dsnn", "dmp_snn", "selective_dmp",
          "lowrank_hebb_snn", "fasthebb_snn", "hebb_snn", "hebb_prior_snn",
          "hebb_dmp_fast", "hebb_dmp_branch", "hebb_seldmp_fast", "hebb_seldmp_branch",
          "dmp_ada", "dmp_conv", "dmp_tri", "dmp_tri_sel", "mts_dmp", "mts_seldmp",
          "dmp_conv_tri", "mts_conv", "sel_conv"]

# grafts and the backbone each reduces to (eta=0 at init)
GRAFT_BACKBONE = {
    "hebb_dmp_fast": "dmp_snn", "hebb_dmp_branch": "dmp_snn",
    "hebb_seldmp_fast": "selective_dmp", "hebb_seldmp_branch": "selective_dmp",
}

# multi-timescale models — every one reduces bit-identically to plain DMP-SNN at
# init (adaptation γ=0, conv=delta, medium readout=0, slow gate=0).
MTS_MODELS = ["dmp_ada", "dmp_conv", "dmp_tri", "dmp_tri_sel", "mts_dmp", "mts_seldmp",
              "dmp_conv_tri", "mts_conv", "sel_conv"]


def _build(name, T=20, H=16):
    return build_model(name, input_size=1, hidden_sizes=[H], num_classes=10, n_steps=T)


def test_registry():
    assert set(MODELS).issubset(set(MODEL_REGISTRY))


def test_forward_backward_and_ops():
    b, t = 4, 20
    for name in MODELS:
        m = _build(name, T=t)
        x = torch.rand(b, t, 1)
        out = m(x)
        assert out.shape == (b, 10), f"{name} bad output shape {out.shape}"
        out.sum().backward()  # gradients must flow through the surrogate
        stats = m.op_stats()
        assert stats["dense_macs"] > 0 and stats["syn_ops"] >= 0
        assert count_params(m)["trainable"] > 0


def test_dmp_memory_is_frozen():
    m = _build("dmp_snn")
    pnames = [n for n, _ in m.named_parameters()]
    assert not any("memory." in n for n in pnames), "LMU matrices must not be trainable"
    bnames = [n for n, _ in m.named_buffers()]
    assert any("memory.A" in n for n in bnames) and any("memory.fft_H" in n for n in bnames)


def test_skip_interval_changes_nothing_structural():
    # a larger update interval should still produce valid outputs
    m = build_model("dmp_snn", input_size=1, hidden_sizes=[16], num_classes=10,
                    n_steps=20, mem_update_interval=5)
    out = m(torch.rand(3, 20, 1))
    assert out.shape == (3, 10)


def test_selective_memory_is_frozen():
    # the Legendre memory must stay frozen in Selective-DMP too — only the gate
    # (W_g) and the read/write projections are learned.
    m = _build("selective_dmp")
    pnames = [n for n, _ in m.named_parameters()]
    assert not any("memory." in n for n in pnames), "LMU matrices must not be trainable"
    assert any("W_g" in n for n in pnames), "the write gate must be trainable"
    bnames = [n for n, _ in m.named_buffers()]
    assert any("memory.A" in n for n in bnames) and any("memory.fft_H" in n for n in bnames)


def test_selective_reduces_to_dmp():
    # With W_g zero-initialised, g == 1 everywhere, so Selective-DMP must be
    # bit-identical to DMP-SNN once a DMP state_dict is loaded (strict=False).
    torch.manual_seed(0)
    dmp = _build("dmp_snn", T=32, H=16)
    sel = _build("selective_dmp", T=32, H=16)
    missing, _ = sel.load_state_dict(dmp.state_dict(), strict=False)
    assert all("W_g" in k for k in missing), f"unexpected missing keys: {missing}"
    dmp.eval(); sel.eval()
    x = torch.rand(4, 32, 1)
    with torch.no_grad():
        assert torch.allclose(sel(x), dmp(x), atol=1e-5)


def test_grafts_reduce_to_backbone():
    # Each Hebbian graft (eta=0 at init) must be bit-identical to its backbone
    # once the backbone's weights are loaded (strict=False leaves only lateral params).
    for graft, backbone in GRAFT_BACKBONE.items():
        torch.manual_seed(0)
        bb = _build(backbone, T=24, H=16)
        gf = _build(graft, T=24, H=16)
        missing, unexpected = gf.load_state_dict(bb.state_dict(), strict=False)
        assert all("lateral" in k for k in missing), (graft, missing)
        assert len(unexpected) == 0, (graft, unexpected)
        bb.eval(); gf.eval()
        x = torch.rand(4, 24, 1)
        with torch.no_grad():
            assert torch.allclose(gf(x), bb(x), atol=1e-5), graft


def test_mts_reduce_to_dmp():
    # Every multi-timescale model must be bit-identical to DMP-SNN at init once a
    # DMP state_dict is loaded (strict=False leaves only the new, DMP-neutral params).
    for name in MTS_MODELS:
        torch.manual_seed(0)
        dmp = _build("dmp_snn", T=24, H=16)
        mts = _build(name, T=24, H=16)
        missing, unexpected = mts.load_state_dict(dmp.state_dict(), strict=False)
        assert len(unexpected) == 0, (name, unexpected)   # DMP has no keys the model lacks
        dmp.eval(); mts.eval()
        x = torch.rand(4, 24, 1)
        with torch.no_grad():
            assert torch.allclose(mts(x), dmp(x), atol=1e-5), name


def test_assoc_recall_shapes():
    from dmpsnn.data import get_dataset
    tr, te, meta = get_dataset({"name": "assoc_recall", "n_train": 64, "n_test": 32,
                                "batch_size": 16, "num_symbols": 12, "num_pairs": 3})
    xb, yb = next(iter(tr))
    assert xb.shape == (16, meta.n_steps, 12) and int(yb.max()) < 12
    assert (xb.sum(-1) == 2).any(), "binding phase must have co-active pairs"


def test_selective_scan_matches_fft():
    # The recurrent SelectiveLMUMemory scan must match the parallel FFT memory
    # driven by the gated signal (both are the same linear system).
    from dmpsnn.core import LMUFFTMemory, SelectiveLMUMemory
    torch.manual_seed(0)
    d, T = 8, 64
    scan = SelectiveLMUMemory(d, theta=100.0)
    fft = LMUFFTMemory(d, T, theta=100.0)
    u = torch.rand(3, T, 1)
    g = 2.0 * torch.rand(3, T, 1)          # scalar gate in (0, 2)
    m_scan = scan(u, g)
    m_fft = fft(g * u)
    assert torch.allclose(m_scan, m_fft, atol=1e-4)


if __name__ == "__main__":
    test_registry()
    test_forward_backward_and_ops()
    test_dmp_memory_is_frozen()
    test_skip_interval_changes_nothing_structural()
    test_selective_memory_is_frozen()
    test_selective_reduces_to_dmp()
    test_selective_scan_matches_fft()
    test_grafts_reduce_to_backbone()
    test_mts_reduce_to_dmp()
    test_assoc_recall_shapes()
    print("all tests passed")
