"""papers/photon.py(PHOTON の簡略版と比較用の 2 モデル)のテスト。

確かめること:
  - 形状・割り切れない長さ・1 トークンの入力
  - 因果性(未来のトークンを変えても、過去の位置の出力が変わらない)
  - チャンク境界(どのトークンが、どの位置に効くか)
  - 1 トークンずつの生成(KV キャッシュ)のロジットが、教師強制の一括計算と一致する(HierGen は厳密に一致)
  - RecGen: 最上位層への入力が一致すれば HierGen と同じ出力になる(論文 補題 B.5 → 定理 B.6 の仕組み)
  - KV キャッシュの要素数の実測 = 理論式
  - パラメータ数・シード固定の再現性
  - ミューテーション: 実装をわざと壊すと、上のチェックが失敗を検出する
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import papers.photon as ph
from papers.photon import (
    ModelConfig,
    build_model,
    count_parameters,
    kv_elements_formula,
)

V = 23
KINDS = ["vanilla", "block", "photon"]


def small_cfg(**kw) -> ModelConfig:
    base = {"vocab_size": V, "d_model": 32, "n_heads": 2, "d_ff": 48, "max_pos": 512, "n_layers": 4,
                "n_block_layers": 2, "n_token_layers": 2, "n_enc1_layers": 1, "n_enc2_layers": 1,
                "n_dec2_layers": 1, "n_dec1_layers": 1}
    base.update(kw)
    return ModelConfig(**base)


def make(kind, seed=0, **kw):
    torch.manual_seed(seed)
    return build_model(kind, small_cfg(**kw)).eval()


def tokens(B=2, T=48, seed=1):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


def changed_positions(model, idx, k) -> torch.Tensor:
    """トークン k を変えたとき、出力(ロジット)が変わった位置の真偽 (T,)。"""
    x2 = idx.clone()
    x2[:, k] = (x2[:, k] + 1) % V
    with torch.no_grad():
        d = (model(idx) - model(x2)).abs().amax(dim=(0, 2))
    return d > 1e-5


def leaks(model, T=48) -> bool:
    """どれかの k で、位置 ≤ k の出力が変わったら「未来が漏れている」。"""
    idx = tokens(T=T)
    return any(bool(changed_positions(model, idx, k)[:k + 1].any()) for k in range(T))


# ---------------------------------------------------------------------------
# 形状と境界
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("T", [1, 7, 16, 37, 48])
def test_shapes_including_lengths_not_divisible_by_chunk(kind, T):
    m = make(kind)
    out = m(tokens(T=T))
    assert out.shape == (2, T, V)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("kind", KINDS)
def test_prefix_output_equals_prefix_of_longer_input(kind):
    """割り切れない長さは右に詰め物をするが、因果なので、長い入力の先頭と同じ出力になる。"""
    m = make(kind)
    idx = tokens(T=64)
    with torch.no_grad():
        assert torch.allclose(m(idx[:, :37]), m(idx)[:, :37], atol=1e-5)


def test_d_model_must_be_divisible_by_chunk():
    with pytest.raises(AssertionError):
        make("photon", c1=3)
    with pytest.raises(AssertionError):
        make("block", block_len=3)


# ---------------------------------------------------------------------------
# 因果性とチャンク境界
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_causality_no_future_leak(kind):
    assert not leaks(make(kind))


def test_chunk_boundaries_which_tokens_reach_which_positions():
    """PHOTON(C1=C2=4、メタ文脈 16 トークン)の情報の流れ。

    - トークン k は、同じ層 1 チャンク(4 トークン)の後ろの位置に効く(局所デコーダ)。
    - 前のメタ文脈のトークン(k < 16)は、次のメタ文脈の全位置(16〜31)に効く(最上位層 X^(2)_{g-1} 経由)。
    - 同じメタ文脈の、別の層 1 チャンクのトークン(16〜19)は、20〜31 には効かない
      (簡略化 5: メタ文脈の中では、層 2 のデコーダに実トークンを戻さない)。
    """
    m = make("photon")
    idx = tokens(T=48)
    c = changed_positions(m, idx, 17)
    assert c[18] and c[19]                    # 同じチャンクの後ろ
    assert not c[20:32].any()                 # 同じメタ文脈の別チャンクには効かない
    assert c[32:48].all()                     # 次のメタ文脈には効く
    c = changed_positions(m, idx, 3)
    assert c[16:32].all()


def test_block_transformer_boundaries():
    """Block Transformer(C=4): トークン k は、次のブロック以降の全位置に効く。"""
    m = make("block")
    idx = tokens(T=24)
    c = changed_positions(m, idx, 5)
    assert c[6] and c[7] and c[8:24].all()
    assert not c[:6].any()


# ---------------------------------------------------------------------------
# 生成(KV キャッシュ)と教師強制の整合
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind,mode", [("vanilla", None), ("block", None), ("photon", "hier")])
@pytest.mark.parametrize("P", [0, 5, 16, 21])
def test_incremental_decode_matches_teacher_forcing(kind, mode, P):
    m = make(kind)
    idx = tokens(T=45)
    kw = {"mode": mode} if mode else {}
    with torch.no_grad():
        full = m(idx)
        _, logits, _ = m.decode(idx[:, :P], 45 - P, forced=idx[:, P:], **kw)
    assert torch.allclose(logits, full[:, P:], atol=1e-4)


def test_recgen_equals_hiergen_for_first_meta_context_then_may_differ():
    """RecGen と HierGen の違いは、メタ文脈を生成し終えて最上位層を更新するところだけ。"""
    m = make("photon")
    idx = tokens(T=64)
    with torch.no_grad():
        _, lh, _ = m.decode(idx[:, :16], 48, forced=idx[:, 16:], mode="hier")
        _, lr, _ = m.decode(idx[:, :16], 48, forced=idx[:, 16:], mode="rec")
    assert torch.allclose(lh[:, :16], lr[:, :16], atol=1e-6)
    assert not torch.allclose(lh[:, 16:], lr[:, 16:], atol=1e-3)   # 学習前は再帰的一貫性が無い


def test_recgen_matches_hiergen_when_top_level_inputs_agree(monkeypatch):
    """論文の補題 B.5 → 定理 B.6 の仕組み: 最上位層への入力 A^(2) が両者で同じなら、出力も同じ。

    チャンカー C^(2) の出力を入力に依らない定数に差し替えて、A^(2)(エンコーダ側) = A^(2)(デコーダ側) を作る。
    """
    m = make("photon")
    const = torch.randn(m.cfg.d_model)
    monkeypatch.setattr(m, "summarize2",
                        lambda x1: const.expand(x1.size(0), x1.size(1) // m.cfg.c2, -1))
    idx = tokens(T=64)
    with torch.no_grad():
        th, _, _ = m.decode(idx[:, :16], 48, mode="hier")
        tr, _, _ = m.decode(idx[:, :16], 48, mode="rec")
        _, lh, _ = m.decode(idx[:, :16], 48, forced=idx[:, 16:], mode="hier")
        _, lr, _ = m.decode(idx[:, :16], 48, forced=idx[:, 16:], mode="rec")
    assert torch.equal(th, tr)
    assert torch.allclose(lh, lr, atol=1e-6)


def test_recgen_drops_level1_encoder_cache():
    m = make("photon")
    _, _, sh = m.decode(tokens(T=32), 32, mode="hier")
    _, _, sr = m.decode(tokens(T=32), 32, mode="rec")
    assert sh["enc1_kv"] > 0 and sr["enc1_kv"] == 0
    assert sr["enc2_kv"] == sh["enc2_kv"]


def test_decode_boundaries_and_errors():
    m = make("photon")
    out = m.generate(tokens(T=5), 7, mode="rec")            # プロンプトも生成数も 16 で割り切れない
    assert out.shape == (2, 12)
    assert m.generate(tokens(T=0), 3, mode="hier").shape == (2, 3)
    with pytest.raises(ValueError):
        m.decode(tokens(T=16), 4, mode="other")
    g = torch.Generator().manual_seed(0)
    s1 = m.generate(tokens(T=16), 20, greedy=False, generator=g, mode="rec")
    g = torch.Generator().manual_seed(0)
    s2 = m.generate(tokens(T=16), 20, greedy=False, generator=g, mode="rec")
    assert torch.equal(s1, s2)                                # サンプリングも乱数を固定すれば同じ


# ---------------------------------------------------------------------------
# KV キャッシュの理論式
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind,mode", [("vanilla", None), ("block", None), ("photon", "hier"), ("photon", "rec")])
@pytest.mark.parametrize("P,n,B", [(16, 32, 1), (21, 40, 2), (64, 64, 3)])
def test_kv_memory_formula_matches_measured(kind, mode, P, n, B):
    m = make(kind)
    kw = {"mode": mode} if mode else {}
    _, _, st = m.decode(tokens(B=B, T=P), n, **kw)
    f = kv_elements_formula(kind, m.cfg, P + n, B, mode or "rec")
    assert st["global_kv"] == f["global_kv"]
    assert st["local_kv_peak"] == f["local_kv_peak"]
    assert st["global_kv_bytes"] == 4 * f["global_kv"]       # fp32


def test_kv_formula_asymptotic_ratios():
    """長い文脈では、大域 KV の比が「層数の比 × 圧縮率」に近づく(論文 §2.3.2 の O(T) vs O(T/C̄_L))。"""
    cfg = ModelConfig(vocab_size=V)                          # 既定: 通常 8 層、PHOTON 2+2+2+2、C1=C2=4
    T = 2 ** 14
    van = kv_elements_formula("vanilla", cfg, T)["global_kv"]
    rec = kv_elements_formula("photon", cfg, T, mode="rec")["global_kv"]
    hier = kv_elements_formula("photon", cfg, T, mode="hier")["global_kv"]
    blk = kv_elements_formula("block", cfg, T)["global_kv"]
    assert van / rec == pytest.approx(8 / 2 * 16)
    assert van / hier == pytest.approx(8 / (2 / 4 + 2 / 16))
    assert van / blk == pytest.approx(8 / 4 * 4)
    # 局所デコーダの KV は T に依らない
    assert (kv_elements_formula("photon", cfg, 64)["local_kv_peak"]
            == kv_elements_formula("photon", cfg, T)["local_kv_peak"])


# ---------------------------------------------------------------------------
# パラメータ数・損失・再現性
# ---------------------------------------------------------------------------


def test_parameter_counts_are_matched_and_exclude_rope_tables():
    cfg = ModelConfig(vocab_size=100)
    n = {k: count_parameters(build_model(k, cfg)) for k in KINDS}
    for k in KINDS:
        assert abs(n[k] - n["vanilla"]) / n["vanilla"] < 0.15
    m = build_model("photon", cfg)
    assert not any("cos" in k or "sin" in k for k in m.state_dict())
    D, R = cfg.d_model, cfg.r
    assert count_parameters(m.converter1) == D * R * D + R * D          # Linear(D, R·D)
    assert count_parameters(m.chunker2) == cfg.c2 * D * D + D           # 連結 + 線形


def test_photon_loss_adds_weighted_reconstruction_term():
    idx = tokens(T=32)
    m0 = make("photon", alpha=0.0)
    m1 = make("photon", alpha=0.5)
    l0, p0 = m0.loss(idx)
    l1, p1 = m1.loss(idx)
    assert torch.allclose(l0, p0["token"])
    assert torch.allclose(l1, p1["token"] + 0.5 * p1["rec"], atol=1e-6)
    assert 0 <= float(p1["rec"]) <= 2                                   # コサイン距離の範囲


def test_reconstruction_target_gradient_can_be_stopped():
    """rec_stop_grad は、順伝播(損失の値)を変えず、エンコーダ側へ流れる勾配だけを変える。

    デコーダ側の重みは、目標側の勾配を止めても止めなくても、受け取る勾配は同じ。
    """
    idx = tokens(T=32)
    grads, losses = {}, {}
    for sg in (False, True):
        m = make("photon", alpha=1.0, rec_stop_grad=sg).train()
        loss, _ = m.loss(idx)
        loss.backward()
        losses[sg] = loss.item()
        grads[sg] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    assert losses[False] == pytest.approx(losses[True], abs=1e-6)
    assert torch.allclose(grads[False]["decoder1.blocks.0.w2.weight"], grads[True]["decoder1.blocks.0.w2.weight"])
    assert not torch.allclose(grads[False]["emb_enc.weight"], grads[True]["emb_enc.weight"])


@pytest.mark.parametrize("kind", KINDS)
def test_same_seed_reproduces_training_other_seed_does_not(kind):
    def train(seed):
        m = make(kind, seed=seed).train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        losses = []
        for _ in range(3):
            loss, _ = m.loss(tokens(T=32))
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        return losses

    assert train(0) == train(0)
    assert train(0) != train(1)


@pytest.mark.parametrize("kind", KINDS)
def test_initial_gradients_are_finite_and_moderate(kind):
    """回帰テスト: 開始潜在をゼロで初期化すると、全ゼロのベクトルが RMSNorm を通り、勾配が無限大になった。"""
    m = make(kind, alpha=0.3, d_model=64, n_heads=4).train()
    loss, _ = m.loss(tokens(B=4, T=256))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), float("inf"))
    assert torch.isfinite(norm) and float(norm) < 1e3


def test_small_photon_can_memorize_a_sequence():
    """学習の配線の確認: 1 本の系列なら損失が大きく下がる。"""
    m = make("photon").train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    idx = tokens(B=1, T=32)
    first = None
    for _ in range(120):
        loss, _ = m.loss(idx)
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.3 * first


# ---------------------------------------------------------------------------
# ミューテーション: 壊すと検出できること
# ---------------------------------------------------------------------------


def test_mutation_noncausal_attention_is_detected(monkeypatch):
    """注意の因果マスクを外す(is_causal=False)と、因果性のチェックで漏れが見つかる。"""
    real = ph.F.scaled_dot_product_attention
    monkeypatch.setattr(ph.F, "scaled_dot_product_attention",
                        lambda q, k, v, is_causal=False: real(q, k, v, is_causal=False))
    assert leaks(make("vanilla"))
    assert leaks(make("photon"))


def test_mutation_off_by_one_chunker_is_detected(monkeypatch):
    """チャンカーが 1 トークン先までまとめてしまう(境界のずれ)と、漏れが見つかる。"""
    real = ph.PhotonLM.encode_units
    monkeypatch.setattr(ph.PhotonLM, "encode_units", lambda self, t: real(self, torch.roll(t, -1, dims=1)))
    assert leaks(make("photon"))


def test_mutation_wrong_kv_accounting_is_detected():
    """RecGen の理論式に層 1 の KV を足す(=HierGen の式)と、実測と合わない。"""
    m = make("photon")
    _, _, st = m.decode(tokens(T=32), 32, mode="rec")
    assert st["global_kv"] != kv_elements_formula("photon", m.cfg, 64, 2, mode="hier")["global_kv"]


# ---------------------------------------------------------------------------
# 比較スクリプトの動作確認(小さな設定で数十秒)
# ---------------------------------------------------------------------------


def test_compare_script_quick_end_to_end(tmp_path):
    pytest.importorskip("matplotlib")  # 図の生成に必要(無ければ skip)
    import scripts.photon_compare as pc
    R = pc.main(["all", "--quick", "--workdir", str(tmp_path / "w"), "--out", str(tmp_path / "o"),
                 "--threads", "2"])
    saved = json.loads((tmp_path / "o" / "data" / "photon_results.json").read_text(encoding="utf-8"))
    assert set(saved["main"]) == set(KINDS)
    for r in R["throughput"]:
        assert r["measured_global_kv"] == r["theory_global_kv"]
        assert r["measured_local_kv_peak"] == r["theory_local_kv_peak"]
        assert r["tokens_per_s_mean"] > 0
    pngs = sorted(p.name for p in (tmp_path / "o" / "img").glob("photon_*.png"))
    assert "photon_throughput.png" in pngs and "photon_throughput_en.png" in pngs
