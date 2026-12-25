"""『実装まとめ』(docs/implementation_summary.md)の数値と図を作る。

    python scripts/make_summary_figures.py              # 実測 → JSON → 図(CPU で数分)
    python scripts/make_summary_figures.py --plot-only  # 保存済みの JSON から図だけ描き直す

出力:
    docs/data/implementation_summary.json  … 図と doc の表に使う数値(すべて、このスクリプトが実行して得たもの)
    docs/img/impl_*.png                    … 日本語ラベルの図
    docs/img/en/impl_*.png                 … 英語ラベルの図

学習は train.py の main() をそのまま呼ぶので、`python train.py ...` と同じ条件になる。
シードは固定しているが、PyTorch の版や CPU が変わると、損失の細かい桁は変わりうる。
"""
import argparse
import contextlib
import io
import json
import math
import platform
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import generate  # noqa: E402
import train  # noqa: E402
from papers.lora import LoRALinear  # noqa: E402
from papers.rmsnorm import RMSNorm  # noqa: E402
from papers.rope import apply_rope  # noqa: E402
from transformer.attention import ScaledDotProductAttention  # noqa: E402
from transformer.positional_encoding import PositionalEncoding  # noqa: E402

DATA = ROOT / "docs" / "data" / "implementation_summary.json"
TASKS = ("generation", "sentiment", "summarization")
CPU = torch.device("cpu")


# ---------------------------------------------------------------- 実測

def run_train(path: Path, **options) -> tuple[list[dict], float]:
    """train.py を実行し、(エポックごとの損失, 秒数) を返す。モデルは path に保存される。"""
    argv = ["--save_path", str(path)]
    for key, value in options.items():
        argv += [f"--{key}", str(value)]
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()), torch.enable_grad():
        history = train.main(argv)
    return history, time.perf_counter() - start


def load_trained(path: Path, task: str):
    state, tokenizer, args = generate.load_checkpoint(str(path), CPU)
    model = generate.build_model_from_args(task, tokenizer, args)
    model.load_state_dict(state)
    return model.eval(), tokenizer


def default_model(task: str):
    """train.py の既定値(d_model=128, 4 ヘッド, 2 層, max_length=64)でモデルを作る。"""
    args = argparse.Namespace(max_length=64, d_model=128, num_heads=4, num_layers=2)
    tokenizer, _ = train.build_tokenizer_and_dataset(task, train.get_sample_data(task), args)
    torch.manual_seed(0)
    return train.build_model(task, tokenizer, args).eval(), tokenizer


def measure_learning(tmp: Path) -> dict:
    """3 タスク × 学習率 2 通りの学習曲線(100 エポック)。"""
    out = {}
    for task in TASKS:
        vocab = default_model(task)[1].vocab_size
        classes = 3 if task == "sentiment" else vocab
        out[task] = {"vocab_size": vocab, "chance_loss": math.log(classes), "runs": {}}
        for lr in ("1e-4", "1e-3"):
            history, sec = run_train(tmp / "curve.pt", task=task, epochs=100, lr=lr)
            out[task]["runs"][lr] = {"train": [h["train_loss"] for h in history],
                                     "val": [h["val_loss"] for h in history], "seconds": sec}
            print(f"[learning] {task} lr={lr}: train {history[0]['train_loss']:.3f} -> "
                  f"{history[-1]['train_loss']:.3f}, val {history[-1]['val_loss']:.3f} ({sec:.1f}s)")
    return out


SWEEP = {"lr": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2), "d_model": (32, 64, 128, 256), "num_heads": (1, 2, 4, 8),
         "num_layers": (1, 2, 4), "batch_size": (2, 4, 8, 12)}
SWEEP_BASE = {"task": "generation", "epochs": 50, "lr": 1e-3, "d_model": 128, "num_heads": 4,
              "num_layers": 2, "batch_size": 4}


def measure_sweep(tmp: Path) -> dict:
    """基準から 1 つだけ変えて学習する。シードを変えると、初期値だけでなく学習/検証の分け方も変わる。"""
    cache, out = {}, {}
    for name, values in SWEEP.items():
        out[name] = []
        for value in values:
            options = {**SWEEP_BASE, name: value}
            key = tuple(options.items())
            if key not in cache:
                runs = [run_train(tmp / "sweep.pt", **options, seed=seed) for seed in (0, 1, 2)]
                state = torch.load(tmp / "sweep.pt", weights_only=True)["model_state"]
                cache[key] = {
                    "train": [h[-1]["train_loss"] for h, _ in runs],
                    "val": [h[-1]["val_loss"] for h, _ in runs],
                    "best_val": [min(e["val_loss"] for e in h) for h, _ in runs],
                    # pe は buffer、output_head は token_embedding と同じテンソルなので数えない
                    "params": sum(v.numel() for k, v in state.items()
                                  if not k.endswith(".pe") and k != "output_head.weight"),
                    "seconds": sum(s for _, s in runs) / len(runs)}
            out[name].append({"value": value, **cache[key]})
            print(f"[sweep] {name}={value}: train {cache[key]['train']} val {cache[key]['val']}")
    return {"base": SWEEP_BASE, "seeds": [0, 1, 2], "results": out}


def part_of(name: str) -> str:
    """パラメータ名 → 部品の種類。"""
    if "embedding" in name:
        return "embedding"
    if "attn" in name:
        return "attention"
    if "ffn" in name:
        return "ffn"
    if "norm" in name:
        return "norm"
    return "head"   # output_proj / classifier


def row_of(name: str) -> str:
    """パラメータ名 → 図の行(どの層か)。"""
    pieces = name.split(".")
    side = "enc" if "encoder" in pieces else "dec" if "decoder" in pieces else "layer"
    if "layers" in pieces:
        return f"{side} {int(pieces[pieces.index('layers') + 1]) + 1}"
    if "embedding" in name:
        return "embedding" if side != "dec" else "dec embedding"
    return "final norm" if "norm" in name else "head"


def count_parameters(model: nn.Module) -> dict:
    """{行: {部品: 個数}}。model.parameters() と同じく、共有している重みは 1 回だけ数える。"""
    rows: dict[str, Counter] = {}
    for name, p in model.named_parameters():
        rows.setdefault(row_of(name), Counter())[part_of(name)] += p.numel()
    return {row: dict(parts) for row, parts in rows.items()}


def measure_params() -> dict:
    out = {}
    for task in TASKS:
        model, _ = default_model(task)
        out[task] = {"total": sum(p.numel() for p in model.parameters()), "rows": count_parameters(model)}
    return out


@contextlib.contextmanager
def record_attention(model: nn.Module):
    """forward 中の注意の重みを、モジュールの順に集める(モデルのコードは変えない)。"""
    weights, hooks = [], []
    for m in model.modules():
        if isinstance(m, ScaledDotProductAttention):
            hooks.append(m.register_forward_hook(lambda _m, _in, out: weights.append(out[1][0].detach())))
    try:
        yield weights
    finally:
        for h in hooks:
            h.remove()


def rounded(t: torch.Tensor) -> list:
    return [[round(v, 4) for v in row] for row in t.tolist()]


@torch.no_grad()
def measure_attention_and_sampling(tmp: Path) -> dict:
    """学習済み GPT / BERT の注意の重みと、温度ごとの次トークンの確率。"""
    gpt_opts = {"task": "generation", "epochs": 100, "lr": 1e-3, "val_ratio": 0}
    history, _ = run_train(tmp / "gpt.pt", **gpt_opts)
    gpt, tok = load_trained(tmp / "gpt.pt", "generation")
    ids = torch.tensor([tok.encode("to be or not to be that is the question", add_bos=True)])
    with record_attention(gpt) as masked:
        gpt(ids)
    with record_attention(gpt) as unmasked:   # GPT.forward と同じ計算を、マスクだけ外して行う
        x = gpt.pos_encoding(gpt.token_embedding(ids) * gpt.d_model ** 0.5)
        for layer in gpt.layers:
            x = layer(x, None)
    out = {"gpt": {"options": gpt_opts, "final_train_loss": history[-1]["train_loss"],
                   "tokens": [tok.id2token[i] for i in ids[0].tolist()],
                   "masked": rounded(masked[0].mean(0)), "unmasked": rounded(unmasked[0].mean(0)),
                   "heads": [rounded(h) for h in masked[-1]],
                   "future_masked": masked[0].triu(1).sum(-1).mean().item(),
                   "future_unmasked": unmasked[0].triu(1).sum(-1).mean().item()}}

    bert_opts = {"task": "sentiment", "epochs": 30, "lr": 1e-3, "val_ratio": 0}
    history, _ = run_train(tmp / "bert.pt", **bert_opts)
    bert, btok = load_trained(tmp / "bert.pt", "sentiment")
    bids = torch.tensor([btok.encode("it was okay nothing special but not bad either", add_cls=True)])
    with record_attention(bert) as w:
        bert(bids)
    out["bert"] = {"options": bert_opts, "final_train_loss": history[-1]["train_loss"],
                   "tokens": [btok.id2token[i] for i in bids[0].tolist()], "weights": rounded(w[0].mean(0)),
                   "future": w[0].triu(1).sum(-1).mean().item()}

    # 学習前の注意の鋭さ: 各行の最大の重みの平均(1 なら 1 か所だけを見る。10 語なので、均等なら 0.1)
    out["init_max_weight"] = {}
    for task in ("generation", "sentiment"):
        model, t = default_model(task)
        words = torch.arange(10, 20).unsqueeze(0)
        if task == "generation":              # 条件をそろえるため、どちらも因果マスクなしで比べる
            x = model.pos_encoding(model.token_embedding(words) * model.d_model ** 0.5)
            with record_attention(model) as w:
                model.layers[0](x, None)
        else:
            with record_attention(model) as w:
                model(words)
        out["init_max_weight"][task] = w[0].max(-1).values.mean().item()
    print("[init attention]", out["init_max_weight"])

    # 続きの生成(温度 0 = 毎回同じ出力)。README の例と同じ条件と、上の GPT を比べる
    readme_opts = {"task": "generation", "epochs": 20}
    run_train(tmp / "readme.pt", **readme_opts)
    out["samples"] = []
    for options, (model, t) in ((readme_opts, load_trained(tmp / "readme.pt", "generation")), (gpt_opts, (gpt, tok))):
        for text in ("the quick brown fox", "machine learning"):
            result = generate.run_generation(model, t, text, CPU, max_new_tokens=12, temperature=0)
            out["samples"].append({"options": options, "prompt": text, "output": result})
            print("[sample]", options, "|", text, "->", result)

    prompt, n = "the", 20000
    logits = gpt(torch.tensor([tok.encode(prompt, add_bos=True)]))[:, -1, :]
    top = logits[0].topk(8).indices
    sampling = {"prompt": prompt, "n_samples": n, "tokens": [tok.id2token[i] for i in top.tolist()], "by_t": {}}
    torch.manual_seed(0)
    for t in (0.5, 1.0, 2.0):
        p = (logits[0] / t).softmax(-1)
        # 実装の _sample() を、top-k / top-p なしで実際に n 回引き、計算した確率と比べる
        drawn = torch.bincount(gpt._sample(logits.expand(n, -1), t, 0, 1.0).squeeze(-1), minlength=len(p)) / n
        default = gpt._sample(logits.expand(n, -1), t, 50, 0.9).unique().numel()
        sampling["by_t"][str(t)] = {
            "prob": p[top].tolist(), "drawn": drawn[top].tolist(), "rest": 1 - p[top].sum().item(),
            "entropy": -(p * p.clamp_min(1e-30).log()).sum().item(),
            "max_abs_diff": (p - drawn).abs().max().item(), "distinct_with_defaults": default}
        print(f"[sampling] T={t}", sampling["by_t"][str(t)])
    out["sampling"] = sampling
    return out


def add_lora(model: nn.Module, r: int) -> int:
    """GPT の全層の W_q と W_v を LoRA に差し替え、ほかを固定する。学習するパラメータ数を返す。"""
    for p in model.parameters():
        p.requires_grad = False
    for layer in model.layers:
        for name in ("W_q", "W_v"):
            setattr(layer.attn, name, LoRALinear(getattr(layer.attn, name), r=r))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def measure_papers() -> dict:
    ids = torch.tensor([[1, 20, 30, 40]])
    lora = {"ranks": [1, 2, 4, 8, 16, 32, 64, 128], "trainable": []}
    base, _ = default_model("generation")
    lora["full_model"] = sum(p.numel() for p in base.parameters())
    lora["target_weights"] = sum(getattr(l.attn, n).weight.numel() for l in base.layers for n in ("W_q", "W_v"))
    diff = 0.0
    for r in lora["ranks"]:
        model, _ = default_model("generation")
        before = model(ids)
        lora["trainable"].append(add_lora(model, r))
        diff = max(diff, (model(ids) - before).abs().max().item())
    lora["max_diff_before_training"] = diff
    layer = LoRALinear(nn.Linear(128, 128), r=8)
    nn.init.normal_(layer.B)
    x = torch.randn(16, 128)
    y = layer(x)
    layer.merge()
    lora["max_diff_after_merge"] = (layer(x) - y).abs().max().item()
    print("[lora]", lora)

    # RoPE: 位置を全部ずらしても内積が変わらないこと、長さが変わらないこと
    torch.manual_seed(0)
    q, k = torch.randn(2, 32).unbind()
    at = lambda v, i: apply_rope(v.view(1, -1), positions=torch.tensor([i]))   # noqa: E731
    shift = max(abs(((at(q, m + s) * at(k, m)).sum() - (at(q, s) * at(k, 0)).sum()).item())
                for m in range(0, 60, 5) for s in range(0, 20, 5))
    v = torch.randn(64, 32)
    dim = 8
    unit = torch.zeros(8, dim)
    unit[:, 0::2] = 1.0                       # 各ペアを (1, 0) にして、回った先を見る
    turned = apply_rope(unit)
    rope = {"dim": dim, "theta": [10000.0 ** (-2 * i / dim) for i in range(dim // 2)],
            "points": [turned[:, 2 * i:2 * i + 2].tolist() for i in range(dim // 2)],
            "max_diff_same_offset": shift,
            "max_norm_change": (apply_rope(v).norm(dim=-1) - v.norm(dim=-1)).abs().max().item()}
    print("[rope]", rope["max_diff_same_offset"], rope["max_norm_change"])

    x = torch.randn(1000, 128) * 3 + 2        # 平均 2・標準偏差 3
    norm = {}
    for name, module in (("LayerNorm", nn.LayerNorm(128)), ("RMSNorm", RMSNorm(128))):
        y = module(x)
        norm[name] = {"params": sum(p.numel() for p in module.parameters()), "mean": y.mean(-1).mean().item(),
                      "std": y.std(-1, unbiased=False).mean().item(),
                      "rms": y.pow(2).mean(-1).sqrt().mean().item()}
    print("[norm]", norm)

    pe = PositionalEncoding(128, 64, dropout=0.0).pe[0]
    sim = pe @ pe.T / 64                      # PE の長さの 2 乗は d_model/2 = 64
    diag = [sim.diagonal(o) for o in range(48)]
    scale = {}
    for task, get in (("generation", lambda m: m.token_embedding), ("sentiment", lambda m: m.encoder.embedding),
                      ("summarization", lambda m: m.transformer.encoder.embedding)):
        emb = get(default_model(task)[0]).weight
        scale[task] = (emb * 128 ** 0.5).pow(2).mean().sqrt().item()
    position = {"pe": rounded(pe), "similarity": [d.mean().item() for d in diag],
                "similarity_spread": max((d.max() - d.min()).item() for d in diag),
                "pe_rms": pe.pow(2).mean().sqrt().item(), "scaled_embedding_rms": scale}
    print("[pe]", position["similarity_spread"], position["pe_rms"], scale)
    return {"lora": lora, "rope": rope, "norm": norm, "position": position}


def measure() -> dict:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        return {"environment": {"python": platform.python_version(), "torch": torch.__version__, "device": "cpu"},
                "params": measure_params(), **measure_papers(), **measure_attention_and_sampling(tmp),
                "learning": measure_learning(tmp), "sweep": measure_sweep(tmp)}


# ---------------------------------------------------------------- 図

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
REF = {"color": INK2, "lw": 1.5, "ls": (0, (6, 4))}


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"], "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 2, "legend.frameon": False, "figure.constrained_layout.use": True})
    return plt


def draw_all(data: dict, lang: str) -> None:
    plt = setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ja = lang == "ja"
    out = ROOT / "docs" / "img" / ("" if ja else "en")
    out.mkdir(parents=True, exist_ok=True)
    blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", *RAMP])
    diverging = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])

    def say(japanese: str, english: str) -> str:
        return japanese if ja else english

    def save(fig, name: str) -> None:
        fig.savefig(out / f"impl_{name}.png", dpi=130)
        plt.close(fig)

    def heatmap(ax, matrix, tokens, title, vmax):
        im = ax.imshow(matrix, cmap=blues, vmin=0, vmax=vmax)
        ax.grid(False)
        ax.set_xticks(range(len(tokens)), tokens, rotation=60, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_yticks(range(len(tokens)), tokens, fontsize=8)
        ax.set_title(title, fontsize=9.5)
        return im

    task_name = dict(zip(TASKS, say("生成 (GPT)|感情分析 (BERT)|要約 (Seq2Seq)",
                                    "Generation (GPT)|Sentiment (BERT)|Summarization (Seq2Seq)").split("|")))

    # 1. 学習曲線
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey="col")
    for col, task in enumerate(TASKS):
        d = data["learning"][task]
        for row, lr in enumerate(("1e-4", "1e-3")):
            ax, run = axes[row, col], d["runs"][lr]
            epochs = range(1, len(run["train"]) + 1)
            ax.axhline(d["chance_loss"], **REF, label=say("当てずっぽう (ln N)", "Uniform guess (ln N)"))
            ax.plot(epochs, run["train"], color=BLUE, label=say("学習", "Train"))
            ax.plot(epochs, run["val"], color=ORANGE, label=say("検証", "Validation"))
            ax.set_title(f"{task_name[task]}\nlr = {lr}" + (say("(既定)", " (default)") if row == 0 else ""))
            if row:
                ax.set_xlabel(say("エポック", "Epoch"))
        axes[0, col].set_ylim(bottom=0)   # 列で軸を共有しているので、両方の行を描いた後に決める
    for ax in axes[:, 0]:
        ax.set_ylabel(say("損失", "Loss"))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "learning_curves")

    # 2. 注意の重み: 因果マスクあり / なし
    gpt, bert = data["gpt"], data["bert"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    vmax = max(max(map(max, m)) for m in (gpt["masked"], gpt["unmasked"], bert["weights"]))
    im = heatmap(axes[0], gpt["masked"], gpt["tokens"], say("GPT: 因果マスクあり(本来の動作)",
                                                           "GPT: causal mask on (normal)"), vmax)
    heatmap(axes[1], gpt["unmasked"], gpt["tokens"], say("同じ重みの GPT: マスクを外した場合",
                                                        "Same GPT weights: mask removed"), vmax)
    heatmap(axes[2], bert["weights"], bert["tokens"], say("BERT: 因果マスクなし(双方向)",
                                                         "BERT: no causal mask (bidirectional)"), vmax)
    axes[0].set_ylabel(say("見る側 (query)", "Query (looks from)"))
    for ax in axes:
        ax.set_xlabel(say("見られる側 (key)", "Key (looks at)"))
    fig.colorbar(im, ax=axes, shrink=0.75, label=say("注意の重み(1 層目・4 ヘッドの平均)",
                                                     "Attention weight (layer 1, mean of 4 heads)"))
    save(fig, "attention_mask")

    # 3. 注意の重み: ヘッドごと
    fig, axes = plt.subplots(1, 4, figsize=(13, 4), sharey=True)
    for i, (ax, w) in enumerate(zip(axes, gpt["heads"])):
        im = heatmap(ax, w, gpt["tokens"], say(f"ヘッド {i + 1}", f"Head {i + 1}"), 1)
        ax.set_xlabel(say("見られる側 (key)", "Key (looks at)"))
    axes[0].set_ylabel(say("見る側 (query)", "Query (looks from)"))
    fig.colorbar(im, ax=axes, shrink=0.8, label=say("注意の重み(2 層目)", "Attention weight (layer 2)"))
    save(fig, "attention_heads")

    # 4. 位置エンコーディング
    pos = data["position"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=[1.4, 1])
    im = a.imshow(pos["pe"], cmap=diverging, vmin=-1, vmax=1, aspect="auto")
    a.grid(False)
    a.set(xlabel=say("埋め込みの次元", "Embedding dimension"), ylabel=say("位置", "Position"),
          title=say("サイン・コサイン位置符号化の値", "Sinusoidal positional encoding"))
    fig.colorbar(im, ax=a)
    b.plot(pos["similarity"], color=BLUE)
    b.set(xlabel=say("位置の差 k", "Offset k"), ylabel=say("内積 ÷ 64", "Dot product / 64"), ylim=(0, 1.03),
          title=say("PE(p)·PE(p+k) は差 k だけで決まる", "PE(p)·PE(p+k) depends only on k"))
    save(fig, "positional_encoding")

    # 5. RoPE の回転
    rope = data["rope"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharex=True, sharey=True)
    shades = LinearSegmentedColormap.from_list("ord", RAMP[1:])
    circle = [(math.cos(t / 50 * math.pi), math.sin(t / 50 * math.pi)) for t in range(101)]
    for i, (ax, pts) in enumerate(zip(axes, rope["points"])):
        ax.plot(*zip(*circle), color=AXIS, lw=1)
        for m, (x, y) in enumerate(pts):
            ax.plot([0, x], [0, y], color=shades(m / 7), lw=2)
            ax.plot(x, y, "o", ms=8, color=shades(m / 7), mec="white", mew=1.2)
        labelled = range(8) if i == 0 else (0, 7) if i == 1 else ()
        for m in labelled:
            ax.text(pts[m][0] * 1.22, pts[m][1] * 1.22, str(m), ha="center", va="center", fontsize=8.5)
        ax.set(aspect="equal", xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), xticks=(-1, 0, 1), yticks=(-1, 0, 1),
               title=say(f"ペア {i}: 1 つ進むと {rope['theta'][i]:g} rad", f"Pair {i}: {rope['theta'][i]:g} rad/step"))
        ax.title.set_fontsize(9.5)
    fig.supxlabel(say("(1, 0) を位置 0〜7 で回した先(数字と色の濃さ = 位置。dim = 8)",
                      "Where (1, 0) lands at positions 0-7 (number and shade = position; dim = 8)"),
                  fontsize=9.5, color=INK2)
    save(fig, "rope_rotation")

    # 6. LoRA: モデル全体での学習パラメータ数
    lora = data["lora"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lora["ranks"], lora["trainable"], "o-", color=BLUE, ms=8, mec="white", mew=1.5)
    for value, text in ((lora["full_model"], say("モデル全体", "Whole model")),
                        (lora["target_weights"], say("対象の W_q・W_v を直接学習", "Train target W_q, W_v directly"))):
        ax.axhline(value, **REF)
        ax.text(1, value * 1.15, f"{text}: {value:,}", fontsize=9, color=INK2)
    for r, n in zip(lora["ranks"], lora["trainable"]):
        if r in (1, 8, 64):
            ax.annotate(f"{n:,}", (r, n), (8, -12), textcoords="offset points", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(500, 900_000)
    ax.set_xticks(lora["ranks"], [str(r) for r in lora["ranks"]])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}K"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel=say("ランク r", "Rank r"), ylabel=say("学習するパラメータ数(対数)", "Trainable parameters (log)"),
           title=say("この GPT の W_q・W_v に LoRA を付けた場合", "LoRA on W_q and W_v of this GPT"))
    save(fig, "lora_rank")

    # 7. 層ごとのパラメータ数
    parts = {"attention": (BLUE, say("Attention(自己 + 交差)", "Attention (self + cross)")), "ffn": (ORANGE, "FFN"),
             "norm": (AQUA, say("LayerNorm(細くて見えない)", "LayerNorm (too thin to see)")), "embedding": (YELLOW, say("埋め込み", "Embedding")),
             "head": (MAGENTA, say("出力・分類ヘッド", "Output / classifier head"))}
    names = {"embedding": say("埋め込み", "Embedding"), "dec embedding": say("Decoder 埋め込み", "Decoder embedding"),
             "final norm": say("最終 LayerNorm", "Final LayerNorm"), "head": say("ヘッド", "Head")}
    prefix = {"layer": say("層", "Layer"), "enc": say("Encoder 層", "Encoder layer"), "dec": say("Decoder 層", "Decoder layer")}
    counts = [len(data["params"][t]["rows"]) for t in TASKS]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True, height_ratios=counts)
    for ax, task in zip(axes, TASKS):
        d = data["params"][task]
        labels = []
        for y, (row, amounts) in enumerate(d["rows"].items()):
            left = 0
            for part, (color, _) in parts.items():
                n = amounts.get(part, 0)
                if n:
                    ax.barh(y, n, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.2)
                    left += n
            ax.text(left + 3000, y, f"{left:,}", va="center", fontsize=9)
            labels.append(names[row] if row in names else f"{prefix[row.split()[0]]} {row.split()[1]}")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{task_name[task]}  {say('合計', 'total')} {d['total']:,}")
    axes[-1].set_xlim(0, 300_000)
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}K"))
    axes[-1].set_xlabel(say("パラメータ数", "Parameters"))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in parts.values()], [t for _, t in parts.values()],
               loc="outside lower center", ncols=5)
    save(fig, "param_breakdown")

    # 8. 温度
    s = data["sampling"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharex=True, sharey=True)
    for ax, (t, d) in zip(axes, s["by_t"].items()):
        ys = range(len(s["tokens"]))
        ax.barh(ys, d["prob"], height=0.6, color=BLUE, label=say("計算した確率 softmax(logit / T)",
                                                                 "Computed: softmax(logit / T)"))
        ax.plot(d["drawn"], ys, "o", ms=8, color=ORANGE, mec="white", mew=1.5,
                label=say(f"実際に {s['n_samples']:,} 回引いた割合", f"Share in {s['n_samples']:,} actual draws"))
        ax.set_yticks(ys, s["tokens"])
        ax.grid(axis="y", visible=False)
        ax.set_title(say(f"T = {t}  ほかの全語の合計 {d['rest']:.1%}", f"T = {t}  all other words: {d['rest']:.1%}"))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel(say("次に来る確率", "Probability of being next"))
    axes[0].invert_yaxis()
    axes[0].set_ylabel(say(f"「{s['prompt']}」の次の語", f'Word after "{s["prompt"]}"'))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(fig, "temperature")

    # 9. ハイパーパラメータを 1 つずつ変える
    sweep = data["sweep"]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6), sharey=True)
    for ax, (name, results) in zip(axes, sweep["results"].items()):
        xs = range(len(results))
        for key, color, label in (("train", BLUE, say("学習", "Train")), ("val", ORANGE, say("検証", "Validation"))):
            means = [sum(r[key]) / len(r[key]) for r in results]
            ax.vlines(xs, [min(r[key]) for r in results], [max(r[key]) for r in results], color=color, lw=2, alpha=.45)
            ax.plot(xs, means, "o-", color=color, ms=8, mec="white", mew=1.5, label=label)
        ax.set_xticks(xs, [f"{r['value']:g}" + ("*" if r["value"] == sweep["base"][name] else "") for r in results])
        ax.set_title(f"--{name}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(say("50 エポック後の損失", "Loss after 50 epochs"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               title=say("点 = 3 シードの平均、縦線 = 最小〜最大、* = 基準", "Dot = mean of 3 seeds, bar = min-max, * = baseline"))
    save(fig, "hparam_sweep")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true", help="実測を省き、保存済みの JSON から図だけ描く")
    args = parser.parse_args(argv)
    if not args.plot_only:
        data = measure()
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    for lang in ("ja", "en"):
        draw_all(data, lang)
    print("図を書き出しました: docs/img/impl_*.png, docs/img/en/impl_*.png")


if __name__ == "__main__":
    main()
