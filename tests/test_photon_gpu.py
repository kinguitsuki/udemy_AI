"""GPU 版の比較(scripts/photon_gpu.py)と、papers/photon.py の GPU・大規模向けの追加部分のテスト。

CPU だけの環境(CI)でも動くもの:
  - dec2_input="enc"(層 2 デコーダの入力の解釈を振る切り替え)の因果性、生成(hier / rec / rec_win)と教師強制の一致、
    チャンク境界、KV の実測 = 理論式、RecGen で層 1 のエンコーダの KV を捨てること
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


@pytest.mark.parametrize("P", [0, 3, 4, 13, 16, 32])   # プロンプトの端: 層 1 チャンク(4)・メタ文脈(16)の境界とその前後
def test_dec2_enc_hiergen_matches_teacher_forcing(P):
    """"enc" の HierGen(再エンコードした X^(1) を G^(2) に戻す)は、教師強制の forward と同じロジットを出す。"""
    m = make("photon", dec2_input="enc")
    idx = tokens(T=53)                                    # 53 = 3 メタ文脈 + 端数(最後のチャンクの途中で止まる)
    _, logits, st = m.decode(idx[:, :P], idx.size(1) - P, forced=idx[:, P:], mode="hier")
    with torch.no_grad():
        full = m(idx)
    assert torch.allclose(logits, full[:, P:], atol=1e-5)
    th = kv_elements_formula("photon", m.cfg, idx.size(1), idx.size(0), "hier")
    assert st["global_kv"] == th["global_kv"] and st["local_kv_peak"] == th["local_kv_peak"]
    assert st["enc1_kv"] > 0                              # HierGen は層 1 のエンコーダの KV を全文脈ぶん持つ


def test_dec2_enc_free_greedy_generation_is_consistent_with_teacher_forcing():
    """強制なしの貪欲生成の結果を、教師強制の forward にもう一度通すと、各位置の argmax が生成したトークンと一致する。"""
    m = make("photon", dec2_input="enc")
    prompt = tokens(T=11)
    gen, logits, _ = m.decode(prompt, 37, mode="hier")
    with torch.no_grad():
        full = m(torch.cat([prompt, gen], 1))[:, prompt.size(1):]
    assert torch.equal(full.argmax(-1), gen)
    assert torch.allclose(logits, full, atol=1e-5)


@pytest.mark.parametrize("mode", ["rec", "rec_win"])
def test_dec2_enc_recgen_discards_layer1_cache_and_kv_matches_formula(mode):
    """RecGen(と当方の rec_win)は prefill の後に層 1 のエンコーダの KV を捨てる。大域 KV は層 2 だけ。局所は文脈長に依らない。"""
    m = make("photon", dec2_input="enc")
    peaks = []
    for P, n in ((5, 40), (21, 140)):
        _, _, st = m.decode(tokens(T=P), n, mode=mode)
        th = kv_elements_formula("photon", m.cfg, P + n, 2, mode)
        assert st["global_kv"] == th["global_kv"] and st["local_kv_peak"] == th["local_kv_peak"]
        assert st["enc1_kv"] == 0 and st["global_kv"] == st["enc2_kv"]
        peaks.append(st["local_kv_peak"])
    assert peaks[0] == peaks[1]


def test_dec2_enc_recgen_variants_agree_with_hier_where_they_should():
    """プロンプトなし: 最初の層 1 チャンク(4 トークン)は 3 手順とも同じ(条件は開始潜在だけ)。
    rec_win は最初のメタ文脈(16 トークン)の中では、窓の層 1 エンコーダ = 全文脈のエンコーダなので HierGen と一致し、
    次のメタ文脈から離れる。rec は 2 つ目の層 1 チャンクから離れる(X^(1) の代わりに X̂^(1) を戻すため)。"""
    m = make("photon", dec2_input="enc")
    idx = tokens(T=48)
    empty = idx[:, :0]
    _, lh, _ = m.decode(empty, 48, forced=idx, mode="hier")
    _, lr, _ = m.decode(empty, 48, forced=idx, mode="rec")
    _, lw, _ = m.decode(empty, 48, forced=idx, mode="rec_win")
    assert torch.allclose(lr[:, :4], lh[:, :4], atol=1e-5) and not torch.allclose(lr[:, 4:8], lh[:, 4:8], atol=1e-4)
    assert torch.allclose(lw[:, :16], lh[:, :16], atol=1e-5) and not torch.allclose(lw[:, 16:], lh[:, 16:], atol=1e-4)


def test_rec_win_requires_dec2_enc():
    with pytest.raises(ValueError):
        make("photon").decode(tokens(T=16), 4, mode="rec_win")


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
    for seed in (0, 1):                                   # 2 回目の実験(複数シード・tag 付き)の通し
        for key, (kind, dec2) in pg.MODEL_KEYS.items():
            pg.train_one(kind, seed, workdir, True, "cpu", dec2=dec2, tag=pg.SECOND_TAG)
    for proc in (0, 1):
        gb = pg.genbench(workdir, True, "cpu", pg.SECOND_TAG, proc)
        assert all(r["kv_match"] for r in gb["rows"])
        assert {r["variant"] for r in gb["rows"]} == {pg.gen_label(k, m) for k, m in pg.GEN_VARIANTS}
    gq = pg.genquality(workdir, True, "cpu", pg.SECOND_TAG, [0, 1])
    enc0 = gq["runs"][pg.main_names(0, pg.SECOND_TAG)["photon_enc"]]
    assert abs(enc0["nll_hier"] - enc0["nll_teacher"]) < 1e-4 and "nll_rec_win" in enc0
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
    sec = R["second"]
    assert sec["seeds"]["photon_enc"]["n"] == 2 and sec["seeds"]["vanilla"]["test"]["std"] is not None
    assert sec["genbench"]["n_procs"] == 2 and all(r["kv_match"] for r in sec["genbench"]["rows"])
    for name in ("seeds", "enc_decode"):
        assert (out / "img" / f"photon_gpu_{name}.png").exists()
        assert (out / "img" / "en" / f"photon_gpu_{name}.png").exists()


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
@pytest.mark.parametrize("kind,mode,dec2", [("vanilla", None, "self"), ("block", None, "self"),
                                           ("photon", "hier", "self"), ("photon", "hier", "enc")])
def test_cuda_incremental_decode_matches_teacher_forcing(kind, mode, dec2):
    m = make(kind, "cuda", dec2_input=dec2)
    idx = tokens(T=40, device="cuda")
    P = 13
    kw = {"mode": mode} if mode else {}
    _, logits, _ = m.decode(idx[:, :P], idx.size(1) - P, forced=idx[:, P:], **kw)
    with torch.no_grad():
        full = m(idx)
    assert torch.allclose(logits, full[:, P:], atol=1e-4)


@cuda
@pytest.mark.parametrize("kind,mode,dec2", [("vanilla", None, "self"), ("block", None, "self"),
                                           ("photon", "hier", "self"), ("photon", "rec", "self"),
                                           ("photon", "hier", "enc"), ("photon", "rec", "enc"),
                                           ("photon", "rec_win", "enc")])
def test_cuda_bf16_kv_formula_matches_measured_and_timing_is_synced(kind, mode, dec2):
    m = make(kind, "cuda", dec2_input=dec2).to(torch.bfloat16)
    P, n, B = 21, 40, 3
    kw = {"mode": mode} if mode else {}
    tm = {}
    _, _, st = m.decode(tokens(B, P, "cuda"), n, timings=tm, **kw)
    th = kv_elements_formula(kind, m.cfg, P + n, B, mode or "rec")
    assert st["global_kv"] == th["global_kv"] and st["local_kv_peak"] == th["local_kv_peak"]
    assert st["global_kv_bytes"] == 2 * st["global_kv"]                # bf16 = 2 バイト
    assert tm["decode_s"] > 0 and tm["prefill_s"] >= 0
