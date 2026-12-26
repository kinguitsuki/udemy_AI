"""GPU 版の比較(scripts/photon_gpu.py)と、papers/photon.py の GPU・大規模向けの追加部分のテスト。

CPU だけの環境(CI)でも動くもの:
  - dec2_input="enc"(層 2 デコーダの入力の解釈を振る切り替え)の因果性と、生成が未実装であることの明示
  - 学習の中断 → 再開が、中断しない学習と同じ結果になる(チェックポイントの往復)
  - prepare → train → bench → analyze → report の通し(小さな偽のコーパス、CPU)
GPU があるときだけ動くもの(skipif): デバイス互換、GPU 上の因果性、生成と教師強制の一致、KV の実測 = 理論式(bf16)
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import scripts.photon_gpu as pg
from papers.photon import ModelConfig, build_model, kv_elements_formula

V = 23
KINDS = ["vanilla", "block", "photon"]
cuda = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() > 0), reason="CUDA がない環境(CI など)では GPU のテストを飛ばす")


def small_cfg(**kw) -> ModelConfig:
    base = {"vocab_size": V, "d_model": 32, "n_heads": 2, "d_ff": 48, "max_pos": 512, "n_layers": 4,
            "n_block_layers": 2, "n_token_layers": 2, "n_enc1_layers": 1, "n_enc2_layers": 1,
            "n_dec2_layers": 1, "n_dec1_layers": 1}
    base.update(kw)
    return ModelConfig(**base)


def make(kind, device="cpu", **kw):
    torch.manual_seed(0)
    return build_model(kind, small_cfg(**kw)).to(device).eval()


def tokens(B=2, T=48, device="cpu"):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(1)).to(device)


def future_leak(model, idx) -> bool:
    """各位置 k のトークンを変えたとき、k 以前の位置の出力が変われば漏れ。"""
    with torch.no_grad():
        base = model(idx)
        for k in range(idx.size(1)):
            x2 = idx.clone()
            x2[:, k] = (x2[:, k] + 1) % V
            if (model(x2)[:, :k + 1] - base[:, :k + 1]).abs().max() > 1e-4:
                # 位置 k の出力はトークン k を予測する(トークン k 自身は見ない)ので、k まで変わってはいけない
                return True
    return False


# ---------------------------------------------------------------------------
# dec2_input="enc"
# ---------------------------------------------------------------------------


def test_dec2_enc_is_causal_and_differs_from_self():
    m_self, m_enc = make("photon"), make("photon", dec2_input="enc")
    m_enc.load_state_dict(m_self.state_dict())            # 同じ重み。違うのは G^(2) の入力だけ
    idx = tokens()
    assert not future_leak(m_enc, idx)
    with torch.no_grad():
        a, b = m_self(idx), m_enc(idx)
    # 最初の層 1 チャンク(4 トークン)は、どちらも開始潜在 + 変換器だけで決まるので一致する
    assert torch.allclose(a[:, :4], b[:, :4], atol=1e-5)
    assert not torch.allclose(a, b, atol=1e-3)


def test_dec2_enc_lets_previous_chunk_in_same_meta_context_reach():
    """"enc" では、同じメタ文脈(16 トークン)の前の層 1 チャンクの実トークンが届く。"self" では届かない(簡略化 5)。"""
    idx = tokens(T=32)
    for mode, expect in (("self", False), ("enc", True)):
        m = make("photon", dec2_input=mode)
        x2 = idx.clone()
        x2[:, 1] = (x2[:, 1] + 1) % V                     # メタ文脈 0 の、層 1 チャンク 0 のトークン
        with torch.no_grad():
            d = (m(idx) - m(x2)).abs().amax(dim=(0, 2))
        assert bool((d[4:16] > 1e-5).any()) == expect, mode


def test_dec2_enc_generation_is_explicitly_not_implemented():
    m = make("photon", dec2_input="enc")
    with pytest.raises(NotImplementedError):
        m.decode(tokens(T=16), 4)


# ---------------------------------------------------------------------------
# スクリプト: 再開と通し
# ---------------------------------------------------------------------------


@pytest.fixture
def workdir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    g = torch.Generator().manual_seed(0)
    words = ["the ", "cat ", "sat ", "on ", "a ", "mat ", "= Title =\n", ", ", ". "]
    for fname, n in (("wiki.train.raw", 6000), ("wiki.valid.raw", 800), ("wiki.test.raw", 800)):
        idx = torch.randint(0, len(words), (n,), generator=g).tolist()
        (raw / fname).write_text("".join(words[i] for i in idx), encoding="utf-8")
    w = tmp_path / "work"
    info = pg.prepare(raw, w)
    assert info["train"]["bytes"] > 10000 and len(info["valid"]["sha256"]) == 64
    return w


def test_resume_after_interruption_gives_identical_result(workdir, monkeypatch, tmp_path):
    ref = pg.train_one("photon", 0, workdir, True, "cpu", tag="ref")
    orig = pg.lr_at

    def boom(step, hp):
        if step == 4:
            raise KeyboardInterrupt("中断のテスト")
        return orig(step, hp)

    monkeypatch.setattr(pg, "lr_at", boom)
    with pytest.raises(KeyboardInterrupt):
        pg.train_one("photon", 0, workdir, True, "cpu", tag="cut")
    assert (workdir / "runs" / "photon_c4x4_a0_r2_s0_cut.ckpt").exists()     # step 3 のチェックポイント
    monkeypatch.setattr(pg, "lr_at", orig)
    res = pg.train_one("photon", 0, workdir, True, "cpu", tag="cut")
    assert not (workdir / "runs" / "photon_c4x4_a0_r2_s0_cut.ckpt").exists()
    assert [c["val_loss"] for c in res["curve"]] == [c["val_loss"] for c in ref["curve"]]
    a = torch.load(workdir / "runs" / "photon_c4x4_a0_r2_s0_ref.pt", weights_only=True)
    b = torch.load(workdir / "runs" / "photon_c4x4_a0_r2_s0_cut.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_gpu_script_quick_end_to_end_on_cpu(workdir, tmp_path):
    pytest.importorskip("matplotlib")
    for kind in KINDS:
        pg.train_one(kind, 0, workdir, True, "cpu")
    pg.train_one("photon", 0, workdir, True, "cpu", c1=8, c2=4)
    pg.train_one("photon", 0, workdir, True, "cpu", dec2="enc")
    b = pg.bench(workdir, True, "cpu")
    assert all(r["kv_match"] for r in b["throughput"])
    an = pg.analyze(workdir, True, "cpu")
    assert "global_swap_delta_nll" in an["runs"]["photon_c4x4_a0_r2_enc_s0"]
    assert "nll_rec" not in an["runs"]["photon_c4x4_a0_r2_enc_s0"]          # enc は生成しない
    out = tmp_path / "out"
    R = pg.report(workdir, out, True)
    assert (out / "data" / "photon_gpu_results.json").exists()
    assert json.loads((out / "data" / "photon_gpu_results.json").read_text(encoding="utf-8"))["runs"]
    for name in ("learning_curves", "kv_memory", "throughput", "chunk_sensitivity", "reconstruction"):
        assert (out / "img" / f"photon_gpu_{name}.png").exists()
        assert (out / "img" / "en" / f"photon_gpu_{name}.png").exists()
    assert R["runs"]["vanilla_s0"]["full_test"]["val_bpb"] > 0


# ---------------------------------------------------------------------------
# GPU があるときだけ
# ---------------------------------------------------------------------------


@cuda
@pytest.mark.parametrize("kind", KINDS)
def test_cuda_device_compat_and_bf16_loss_is_finite(kind):
    m = make(kind, "cuda").train()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss, _ = m.loss(tokens(device="cuda"))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


@cuda
@pytest.mark.parametrize("kind", KINDS)
def test_cuda_causality(kind):
    assert not future_leak(make(kind, "cuda"), tokens(device="cuda"))


@cuda
@pytest.mark.parametrize("kind,mode", [("vanilla", None), ("block", None), ("photon", "hier")])
def test_cuda_incremental_decode_matches_teacher_forcing(kind, mode):
    m = make(kind, "cuda")
    idx = tokens(T=40, device="cuda")
    P = 13
    kw = {"mode": mode} if mode else {}
    _, logits, _ = m.decode(idx[:, :P], idx.size(1) - P, forced=idx[:, P:], **kw)
    with torch.no_grad():
        full = m(idx)
    assert torch.allclose(logits, full[:, P:], atol=1e-4)


@cuda
@pytest.mark.parametrize("kind,mode", [("vanilla", None), ("block", None), ("photon", "hier"), ("photon", "rec")])
def test_cuda_bf16_kv_formula_matches_measured_and_timing_is_synced(kind, mode):
    m = make(kind, "cuda").to(torch.bfloat16)
    P, n, B = 21, 40, 3
    kw = {"mode": mode} if mode else {}
    tm = {}
    _, _, st = m.decode(tokens(B, P, "cuda"), n, timings=tm, **kw)
    th = kv_elements_formula(kind, m.cfg, P + n, B, mode or "rec")
    assert st["global_kv"] == th["global_kv"] and st["local_kv_peak"] == th["local_kv_peak"]
    assert st["global_kv_bytes"] == 2 * st["global_kv"]                # bf16 = 2 バイト
    assert tm["decode_s"] > 0 and tm["prefill_s"] >= 0
