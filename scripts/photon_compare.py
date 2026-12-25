"""PHOTON・Block Transformer・通常の Transformer を同じ条件で学習し、比較する(CPU 向け)。

出力:
  docs/data/photon_results.json   … 全部の数値(学習曲線・メモリ・スループット・チャンク長・RecGen)
  docs/img/photon_*.png           … 日本語版の図、docs/img/photon_*_en.png … 英語版の図

使い方(リポジトリの直下で):
  python scripts/photon_compare.py all                 # 全部を順に(CPU で 1.5〜2 時間ほど)
  python scripts/photon_compare.py train --kind photon --seeds 0 1 2   # 学習だけ(並列に分けて動かせる)
  python scripts/photon_compare.py bench               # メモリ・スループット・RecGen の測定
  python scripts/photon_compare.py report              # JSON と図を書き出す
  python scripts/photon_compare.py all --quick --workdir /tmp/p --out /tmp/p   # 数十秒の動作確認

コーパス: このリポジトリの英語の文書(docs/en/*.md と README.en.md、MIT ライセンス)を文字単位で使う。
外部からのダウンロードはしない。文書が編集されるとコーパスも変わるので、JSON に SHA-256 と文字数を記録する。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from papers.photon import (
    ModelConfig,
    build_model,
    count_parameters,
    kv_elements_formula,
)

CORPUS_FILES = ["README.en.md", "docs/en/architecture.md", "docs/en/ml_fundamentals.md",
                "docs/en/onboarding.md", "docs/en/tutorial.md"]

# 学習の設定(3 モデル共通)
FULL = {"seq_len": 256, "batch": 16, "steps": 800, "eval_every": 50, "lr": 2e-3, "warmup": 50, "weight_decay": 0.1}
QUICK = {"seq_len": 64, "batch": 4, "steps": 6, "eval_every": 3, "lr": 2e-3, "warmup": 2, "weight_decay": 0.1}
# モデルの大きさ(3 モデルで層の総数と幅を揃える: 通常 8 層 / Block 4+4 / PHOTON 2+2+2+2。論文 600M の 16 / 8+8 / 4+4+4+4 と同じ比)
FULL_MODEL = {"d_model": 128, "n_heads": 4, "d_ff": 256}
QUICK_MODEL = {"d_model": 32, "n_heads": 2, "d_ff": 64, "n_layers": 4, "n_block_layers": 2, "n_token_layers": 2,
                   "n_enc1_layers": 1, "n_enc2_layers": 1, "n_dec2_layers": 1, "n_dec1_layers": 1}


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------


def load_corpus() -> tuple[str, dict]:
    text = "\n\n".join((ROOT / f).read_text(encoding="utf-8") for f in CORPUS_FILES)
    info = {"files": CORPUS_FILES, "chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    return text, info


def make_data(seq_len: int):
    text, info = load_corpus()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n_val = len(data) // 10                                  # 末尾 10% を検証用
    train, val = data[:-n_val], data[-n_val:]
    n_win = len(val) // seq_len
    val_windows = val[:n_win * seq_len].view(n_win, seq_len)  # 重ならない窓
    info.update(vocab_size=len(chars), train_chars=len(train), val_chars=len(val), val_windows=n_win)
    return train, val_windows, chars, info


def sample_batch(train: torch.Tensor, batch: int, seq_len: int, gen: torch.Generator) -> torch.Tensor:
    ix = torch.randint(0, len(train) - seq_len, (batch,), generator=gen)
    return torch.stack([train[i:i + seq_len] for i in ix])


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------


def run_name(kind: str, seed: int, c1: int = 4, c2: int = 4, alpha: float = 0.0, sg: bool = False) -> str:
    if kind == "photon":
        return f"photon_c{c1}x{c2}_a{alpha:g}{'sg' if sg else ''}_s{seed}"
    return f"{kind}_s{seed}"


def make_cfg(vocab: int, quick: bool, c1: int = 4, c2: int = 4, alpha: float = 0.0, sg: bool = False) -> ModelConfig:
    return ModelConfig(vocab_size=vocab, c1=c1, c2=c2, alpha=alpha, rec_stop_grad=sg,
                       **(QUICK_MODEL if quick else FULL_MODEL))


@torch.no_grad()
def evaluate(model, val_windows: torch.Tensor, chunk: int = 16) -> dict:
    model.eval()
    tok, rec, n = 0.0, 0.0, 0
    for i in range(0, len(val_windows), chunk):
        x = val_windows[i:i + chunk]
        _, parts = model.loss(x)
        tok += float(parts["token"]) * len(x)
        rec += float(parts.get("rec", 0.0)) * len(x)
        n += len(x)
    model.train()
    return {"val_loss": tok / n, "val_rec": rec / n}


def train_one(kind: str, seed: int, workdir: Path, quick: bool, c1=4, c2=4, alpha=0.0, threads=None,
              sg: bool = False) -> dict:
    if threads:
        torch.set_num_threads(threads)
    hp = QUICK if quick else FULL
    train, val_windows, _, info = make_data(hp["seq_len"])
    cfg = make_cfg(info["vocab_size"], quick, c1, c2, alpha, sg)
    torch.manual_seed(seed)
    model = build_model(kind, cfg)
    gen = torch.Generator().manual_seed(1000 + seed)        # バッチの取り方もシードで固定
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"], betas=(0.9, 0.95))

    def lr_at(step):                                         # 線形ウォームアップ → コサインで 1 割まで
        if step < hp["warmup"]:
            return hp["lr"] * (step + 1) / hp["warmup"]
        p = (step - hp["warmup"]) / max(1, hp["steps"] - hp["warmup"])
        return hp["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    curve, t0 = [], time.perf_counter()
    for step in range(hp["steps"] + 1):
        if step % hp["eval_every"] == 0 or step == hp["steps"]:
            ev = evaluate(model, val_windows)
            curve.append({"step": step, **ev})
        if step == hp["steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss, _ = model.loss(sample_batch(train, hp["batch"], hp["seq_len"], gen))
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):                        # 勾配が壊れたまま黙って学習を続けない
            raise RuntimeError(f"{kind} seed={seed} step={step}: 勾配のノルムが有限ではありません ({gnorm})")
        opt.step()
    name = run_name(kind, seed, c1, c2, alpha, sg)
    res = {"name": name, "kind": kind, "seed": seed, "c1": c1, "c2": c2, "alpha": alpha, "rec_stop_grad": sg,
           "params": count_parameters(model), "train_seconds": time.perf_counter() - t0,
           "curve": curve, "final": curve[-1], "best_val_loss": min(c["val_loss"] for c in curve),
           "hparams": hp, "model": cfg.__dict__, "corpus": info}
    (workdir / "runs").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), workdir / "runs" / f"{name}.pt")
    (workdir / "runs" / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"[train] {name} params={res['params']:,} final val={res['final']['val_loss']:.4f} "
          f"best={res['best_val_loss']:.4f} ({res['train_seconds']:.0f}s)", flush=True)
    return res


def load_model(workdir: Path, kind: str, seed: int, quick: bool, c1=4, c2=4, alpha=0.0, sg=False):
    _, _, _, info = make_data((QUICK if quick else FULL)["seq_len"])
    model = build_model(kind, make_cfg(info["vocab_size"], quick, c1, c2, alpha, sg))
    model.load_state_dict(torch.load(workdir / "runs" / f"{run_name(kind, seed, c1, c2, alpha, sg)}.pt",
                                     weights_only=True))
    return model.eval()


# ---------------------------------------------------------------------------
# 測定: メモリ・スループット・RecGen
# ---------------------------------------------------------------------------

VARIANTS = [("vanilla", None), ("block", None), ("photon", "hier"), ("photon", "rec")]


def variant_label(kind, mode):
    return kind if mode is None else f"photon_{mode}"


def time_decode(model, P: int, n_new: int, batch: int, repeats: int, mode=None, seed=0) -> dict:
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(0, model.cfg.vocab_size, (batch, P), generator=g)
    kw = {"mode": mode} if mode else {}
    model.decode(prompt[:, :min(P, 64)], 8, **kw)           # 暖機(初回の遅さを測らない)
    rates, prefill, stats = [], [], None
    for _ in range(repeats):
        tm = {}
        _, _, stats = model.decode(prompt, n_new, timings=tm, **kw)
        rates.append(batch * n_new / tm["decode_s"])
        prefill.append(tm["prefill_s"])
    return {"tokens_per_s_mean": statistics.mean(rates),
            "tokens_per_s_std": statistics.stdev(rates) if len(rates) > 1 else 0.0,
            "tokens_per_s_all": rates, "prefill_s_mean": statistics.mean(prefill),
            "measured_global_kv": stats["global_kv"], "measured_local_kv_peak": stats["local_kv_peak"],
            "measured_global_kv_bytes": stats["global_kv_bytes"]}


@torch.no_grad()
def recgen_eval(model, val_windows: torch.Tensor, prompt_len: int, gen_len: int) -> dict:
    """RecGen と HierGen の比較。

    nll_*: 検証窓の先頭 prompt_len 文字をプロンプトにし、残りを強制トークンとして与えたときの平均 NLL。
           hier は教師強制と同じ値になる。rec は最上位層をデコーダ側の復元で更新する(実トークンは最上位層に入らない)。
    agree: 先頭 16 窓のプロンプトから貪欲法で gen_len 文字生成し、HierGen と RecGen で一致した文字の割合。
    """
    x = val_windows
    prompt, rest = x[:, :prompt_len], x[:, prompt_len:]
    out = {}
    for mode in ("hier", "rec"):
        _, logits, _ = model.decode(prompt, rest.size(1), forced=rest, mode=mode)
        out[f"nll_{mode}"] = float(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), rest.reshape(-1)))
    p = x[:16, :prompt_len]
    gh, _, _ = model.decode(p, gen_len, mode="hier")
    gr, _, _ = model.decode(p, gen_len, mode="rec")
    out["greedy_agree"] = float((gh == gr).float().mean())
    first = []
    for a, b in zip(gh, gr):
        diff = (a != b).nonzero()
        first.append(int(diff[0]) if len(diff) else gen_len)
    out["first_divergence_mean"] = statistics.mean(first)
    # 潰れの診断: エンコーダ側 X^(1) の、位置どうしのコサイン類似度の平均(1 に近いほど、どの位置でも同じベクトル)
    xs = x[:16]
    logits, X1, _ = model.forward_with_states(xs)
    Xn = torch.nn.functional.normalize(X1.reshape(-1, X1.size(-1)), dim=-1)
    out["x1_mean_cos"] = float((Xn @ Xn.T).mean())
    # 大域文脈の寄与: 最上位層への入力を、バッチ内の別の系列のものと入れ替えたときの NLL の増え方
    base = float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), xs.reshape(-1)))
    orig = model.encoder2.forward
    perm = torch.roll(torch.arange(xs.size(0)), 1)               # 決定的な入れ替え(1 つずらす)
    model.encoder2.forward = lambda inp, *a, **k: orig(inp[perm], *a, **k)
    try:
        lg2 = model(xs)
    finally:
        model.encoder2.forward = orig
    out["global_swap_delta_nll"] = float(torch.nn.functional.cross_entropy(
        lg2.reshape(-1, lg2.size(-1)), xs.reshape(-1))) - base
    return out


def bench(workdir: Path, quick: bool, threads: int) -> dict:
    torch.set_num_threads(threads)
    hp = QUICK if quick else FULL
    _, val_windows, chars, _ = make_data(hp["seq_len"])
    res = {"threads": threads, "torch": torch.__version__}
    models = {k: load_model(workdir, k, 0, quick) for k in ("vanilla", "block", "photon")}
    cfg = models["vanilla"].cfg

    # (ii)(iii) メモリとスループット(文脈長を振る)
    Ps = [64, 128] if quick else [256, 1024, 4096, 8192]
    batches = {1: Ps, 8: Ps[:2] if quick else [256, 1024, 4096]}
    n_new, repeats = (16, 2) if quick else (64, 5)
    tp = []
    for B, plist in batches.items():
        for P in plist:
            for kind, mode in VARIANTS:
                r = time_decode(models[kind], P, n_new, B, repeats, mode)
                th = kv_elements_formula(kind, cfg, P + n_new, B, mode or "rec")
                r.update(variant=variant_label(kind, mode), batch=B, prompt_len=P, n_new=n_new,
                         theory_global_kv=th["global_kv"], theory_local_kv_peak=th["local_kv_peak"])
                tp.append(r)
                print(f"[bench] B={B} P={P} {r['variant']:<12} {r['tokens_per_s_mean']:8.1f}±"
                      f"{r['tokens_per_s_std']:.1f} tok/s  KV={r['measured_global_kv']:,} "
                      f"(theory {th['global_kv']:,})", flush=True)
    res["throughput"] = tp
    # 理論式の曲線(図用)
    Ts = [2 ** k for k in range(6, 15)]
    res["kv_theory_curve"] = {variant_label(k, m): [kv_elements_formula(k, cfg, T, 1, m or "rec")["total"]
                                                     for T in Ts] for k, m in VARIANTS}
    res["kv_theory_T"] = Ts

    # (iv) チャンク長の感度(PHOTON、RecGen)
    chunk = []
    for (c1, c2) in CHUNKS:
        for seed in seeds_chunk(quick):
            f = workdir / "runs" / f"{run_name('photon', seed, c1, c2)}.json"
            if not f.exists():
                continue
            m = load_model(workdir, "photon", seed, quick, c1, c2)
            r = time_decode(m, Ps[1], n_new, 1, 3 if not quick else 2, "rec") if seed == 0 else {}
            chunk.append({"c1": c1, "c2": c2, "seed": seed,
                          "kv_rec_T4096": kv_elements_formula("photon", m.cfg, 4096, 1, "rec")["total"],
                          "kv_hier_T4096": kv_elements_formula("photon", m.cfg, 4096, 1, "hier")["total"],
                          "tokens_per_s_P": r.get("tokens_per_s_mean"), "tokens_per_s_std": r.get("tokens_per_s_std"),
                          "P": Ps[1], "params": count_parameters(m)})
    res["chunk"] = chunk
    res["kv_vanilla_T4096"] = kv_elements_formula("vanilla", cfg, 4096)["total"]
    res["kv_block_T4096"] = kv_elements_formula("block", cfg, 4096)["total"]

    # RecGen と HierGen(α を振る)
    rg = []
    pl, gl = (16, 16) if quick else (64, 64)
    for alpha, sg in RG_VARIANTS:
        for seed in seeds_main(quick):
            f = workdir / "runs" / f"{run_name('photon', seed, 4, 4, alpha, sg)}.json"
            if not f.exists():
                continue
            m = load_model(workdir, "photon", seed, quick, 4, 4, alpha, sg)
            r = recgen_eval(m, val_windows, pl, gl)
            r.update(alpha=alpha, sg=sg, seed=seed, val_rec=json.loads(f.read_text())["final"]["val_rec"])
            rg.append(r)
            print(f"[recgen] a={alpha} s={seed} {r}", flush=True)
    res["recgen"] = rg

    # 生成例(貪欲法、seed 0)
    prompt = val_windows[:1, :64]
    def dec(t):
        return "".join(chars[i] for i in t.tolist())

    res["samples"] = {"prompt": dec(prompt[0])}
    for kind, mode in VARIANTS:
        kw = {"mode": mode} if mode else {}
        res["samples"][variant_label(kind, mode)] = dec(models[kind].generate(prompt, 96, **kw)[0, 64:])
    (workdir / "bench.json").write_text(json.dumps(res, indent=1))
    return res


CHUNKS = [(2, 2), (4, 4), (8, 4)]
RG_VARIANTS = [(0.0, False), (0.3, False), (0.3, True)]   # (α, 目標側の勾配を止めるか)


def rg_key(alpha, sg):
    return f"{alpha:g}" + ("+sg" if sg else "")


def seeds_main(quick):
    return [0] if quick else [0, 1, 2]


def seeds_chunk(quick):
    return [0] if quick else [0, 1]


def all_train_jobs(quick: bool) -> list[dict]:
    jobs = []
    for seed in seeds_main(quick):
        for kind in ("vanilla", "block", "photon"):
            jobs.append({"kind": kind, "seed": seed})
        jobs.append({"kind": "photon", "seed": seed, "alpha": 0.3})
        jobs.append({"kind": "photon", "seed": seed, "alpha": 0.3, "sg": True})
    for (c1, c2) in CHUNKS:
        if (c1, c2) == (4, 4):
            continue
        for seed in seeds_chunk(quick):
            jobs.append({"kind": "photon", "seed": seed, "c1": c1, "c2": c2})
    return jobs


# ---------------------------------------------------------------------------
# 集計と図
# ---------------------------------------------------------------------------

COLORS = {"vanilla": "#257de0", "block": "#f47230", "photon": "#00b894",
          "photon_hier": "#00b894", "photon_rec": "#6a4ce2"}
LABELS = {
    "ja": {"vanilla": "通常の Transformer", "block": "Block Transformer(簡略版)", "photon": "PHOTON(簡略版)",
           "photon_hier": "PHOTON HierGen", "photon_rec": "PHOTON RecGen"},
    "en": {"vanilla": "Vanilla Transformer", "block": "Block Transformer (simplified)",
           "photon": "PHOTON (simplified)", "photon_hier": "PHOTON HierGen", "photon_rec": "PHOTON RecGen"},
}


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def aggregate(workdir: Path, quick: bool) -> dict:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((workdir / "runs").glob("*.json"))}
    bench_res = json.loads((workdir / "bench.json").read_text())
    main = {}
    for kind in ("vanilla", "block", "photon"):
        rs = [runs[run_name(kind, s)] for s in seeds_main(quick) if run_name(kind, s) in runs]
        fin = mean_std([r["final"]["val_loss"] for r in rs])
        best = mean_std([r["best_val_loss"] for r in rs])
        main[kind] = {"params": rs[0]["params"], "seeds": [r["seed"] for r in rs],
                      "final_val_loss_mean": fin[0], "final_val_loss_std": fin[1],
                      "final_val_ppl_mean": statistics.mean(math.exp(r["final"]["val_loss"]) for r in rs),
                      "best_val_loss_mean": best[0], "best_val_loss_std": best[1],
                      "train_seconds_mean": statistics.mean(r["train_seconds"] for r in rs),
                      "curve_steps": [c["step"] for c in rs[0]["curve"]],
                      "curve_mean": [statistics.mean(r["curve"][i]["val_loss"] for r in rs)
                                     for i in range(len(rs[0]["curve"]))],
                      "curve_std": [statistics.stdev([r["curve"][i]["val_loss"] for r in rs]) if len(rs) > 1 else 0
                                    for i in range(len(rs[0]["curve"]))]}
    chunk = []
    for (c1, c2) in CHUNKS:
        rs = [runs[run_name("photon", s, c1, c2)] for s in seeds_main(quick) if run_name("photon", s, c1, c2) in runs]
        b = [x for x in bench_res["chunk"] if (x["c1"], x["c2"]) == (c1, c2)]
        if not rs or not b:
            continue
        fin = mean_std([r["final"]["val_loss"] for r in rs])
        best = mean_std([r["best_val_loss"] for r in rs])
        chunk.append({"c1": c1, "c2": c2, "seeds": [r["seed"] for r in rs], "params": rs[0]["params"],
                      "final_val_loss_mean": fin[0], "final_val_loss_std": fin[1],
                      "best_val_loss_mean": best[0], "best_val_loss_std": best[1],
                      "kv_rec_T4096": b[0]["kv_rec_T4096"], "kv_hier_T4096": b[0]["kv_hier_T4096"],
                      "tokens_per_s": next((x["tokens_per_s_P"] for x in b if x["tokens_per_s_P"]), None),
                      "tokens_per_s_std": next((x["tokens_per_s_std"] for x in b if x["tokens_per_s_P"]), None),
                      "P": b[0]["P"]})
    recgen = {}
    for alpha, sg in RG_VARIANTS:
        rs = [x for x in bench_res["recgen"] if x["alpha"] == alpha and x["sg"] == sg]
        if not rs:
            continue
        key = rg_key(alpha, sg)
        fin = mean_std([runs[run_name("photon", x["seed"], 4, 4, alpha, sg)]["final"]["val_loss"] for x in rs])
        recgen[key] = {k: mean_std([x[k] for x in rs]) for k in
                       ("nll_hier", "nll_rec", "greedy_agree", "first_divergence_mean", "val_rec",
                        "x1_mean_cos", "global_swap_delta_nll")}
        recgen[key]["val_loss"] = fin
        recgen[key]["seeds"] = [x["seed"] for x in rs]
    any_run = next(iter(runs.values()))
    return {"note": "小規模・CPU・小コーパス(文字単位)での比較。論文(6億〜12億パラメータ・Pile・H200)の数値の再現ではない。",
            "quick": quick, "corpus": any_run["corpus"], "hparams": any_run["hparams"],
            "main": main, "throughput": bench_res["throughput"], "kv_theory_T": bench_res["kv_theory_T"],
            "kv_theory_curve": bench_res["kv_theory_curve"], "chunk": chunk,
            "kv_vanilla_T4096": bench_res["kv_vanilla_T4096"], "kv_block_T4096": bench_res["kv_block_T4096"],
            "recgen": recgen, "samples": bench_res["samples"], "bench_threads": bench_res["threads"],
            "torch": bench_res["torch"], "runs": {k: {kk: v[kk] for kk in ("params", "final", "best_val_loss",
                                                                           "train_seconds")} for k, v in runs.items()}}


def plot_all(R: dict, out_img: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})
    out_img.mkdir(parents=True, exist_ok=True)
    written = []
    T = {
        "ja": {"curve_t": "検証損失の学習曲線(平均 ± 標準偏差、{n} シード)", "step": "学習ステップ",
                   "loss": "検証損失(nats / 文字)", "mem_t": "生成時の KV キャッシュ(1 系列あたり、fp32)",
                   "ctx": "文脈長(プロンプト + 生成のトークン数)", "mem": "KV キャッシュ(バイト)",
                   "theory": "線 = 理論式、点 = 実測", "tp_t": "CPU でのデコード速度(B={b}、{r} 回の平均 ± 標準偏差)",
                   "tps": "トークン / 秒", "prompt": "プロンプト長", "ch_t1": "チャンク長 (C1, C2) と検証損失(最良)",
                   "ch_t2": "チャンク長と KV(T=4096、RecGen)", "kvb": "KV キャッシュ(バイト、対数軸)",
                   "rg_t1": "RecGen と HierGen の NLL", "rg_t2": "貪欲生成の一致率(64 文字)", "nll": "検証 NLL(nats / 文字)",
                   "agree": "一致した文字の割合", "sg": "\n目標の勾配を停止", "vanilla_ref": "通常の Transformer", "block_ref": "Block Transformer"},
        "en": {"curve_t": "Validation loss (mean ± std over {n} seeds)", "step": "training step",
                   "loss": "validation loss (nats / char)", "mem_t": "KV cache during generation (per sequence, fp32)",
                   "ctx": "context length (prompt + generated tokens)", "mem": "KV cache (bytes)",
                   "theory": "lines = formula, dots = measured", "tp_t": "CPU decode throughput (B={b}, mean ± std of {r} runs)",
                   "tps": "tokens / s", "prompt": "prompt length", "ch_t1": "Chunk lengths (C1, C2) vs. best validation loss",
                   "ch_t2": "Chunk lengths vs. KV (T=4096, RecGen)", "kvb": "KV cache (bytes, log scale)",
                   "rg_t1": "NLL under RecGen vs. HierGen", "rg_t2": "Greedy agreement (64 chars)",
                   "nll": "validation NLL (nats / char)", "agree": "fraction of identical chars", "sg": "\nstop-grad target",
                   "vanilla_ref": "Vanilla Transformer", "block_ref": "Block Transformer"},
    }
    for lang in ("ja", "en"):
        t, L = T[lang], LABELS[lang]
        sfx = "" if lang == "ja" else "_en"

        # 1. 学習曲線
        fig, ax = plt.subplots(figsize=(7, 4.2))
        n = len(R["main"]["vanilla"]["seeds"])
        for kind in ("vanilla", "block", "photon"):
            m = R["main"][kind]
            s, mu, sd = m["curve_steps"], m["curve_mean"], m["curve_std"]
            ax.plot(s, mu, color=COLORS[kind], label=f"{L[kind]} ({m['params'] / 1e6:.2f}M)")
            ax.fill_between(s, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)],
                            color=COLORS[kind], alpha=0.18, linewidth=0)
        ax.set_xlabel(t["step"]); ax.set_ylabel(t["loss"]); ax.set_title(t["curve_t"].format(n=n))
        lo = min(min(R["main"][k]["curve_mean"]) for k in R["main"])
        ax.set_ylim(lo - 0.1, lo + 1.6); ax.legend(frameon=False)
        fig.tight_layout(); p = out_img / f"photon_learning_curves{sfx}.png"; fig.savefig(p, dpi=130); plt.close(fig)
        written.append(p)

        # 2. KV メモリ(理論 + 実測)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        Ts = R["kv_theory_T"]
        for v, ys in R["kv_theory_curve"].items():
            ax.plot(Ts, [y * 4 for y in ys], color=COLORS[v], label=L[v],
                    linestyle="--" if v == "photon_hier" else "-")
            pts = [r for r in R["throughput"] if r["variant"] == v and r["batch"] == 1]
            ax.scatter([r["prompt_len"] + r["n_new"] for r in pts],
                       [(r["measured_global_kv"] + r["measured_local_kv_peak"]) * 4 for r in pts],
                       color=COLORS[v], s=64, zorder=3, edgecolor="white", linewidth=2)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(t["ctx"]); ax.set_ylabel(t["mem"]); ax.set_title(t["mem_t"])
        ax.text(0.02, 0.97, t["theory"], transform=ax.transAxes, va="top", fontsize=9, color="#666666")
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout(); p = out_img / f"photon_kv_memory{sfx}.png"; fig.savefig(p, dpi=130); plt.close(fig)
        written.append(p)

        # 3. スループット
        bs = sorted({r["batch"] for r in R["throughput"]})
        fig, axes = plt.subplots(1, len(bs), figsize=(6 * len(bs), 4.2), squeeze=False)
        for ax, b in zip(axes[0], bs):
            reps = None
            for v in ("vanilla", "block", "photon_hier", "photon_rec"):
                pts = sorted([r for r in R["throughput"] if r["variant"] == v and r["batch"] == b],
                             key=lambda r: r["prompt_len"])
                reps = len(pts[0]["tokens_per_s_all"])
                ax.errorbar([r["prompt_len"] for r in pts], [r["tokens_per_s_mean"] for r in pts],
                            yerr=[r["tokens_per_s_std"] for r in pts], color=COLORS[v], label=L[v],
                            marker="o", markersize=7, capsize=4,
                            linestyle="--" if v == "photon_hier" else "-")
            ax.set_xscale("log", base=2); ax.set_xlabel(t["prompt"]); ax.set_ylabel(t["tps"])
            ax.set_title(t["tp_t"].format(b=b, r=reps)); ax.set_ylim(bottom=0)
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1)); p = out_img / f"photon_throughput{sfx}.png"; fig.savefig(p, dpi=130); plt.close(fig)
        written.append(p)

        # 4. チャンク長の感度
        if R["chunk"]:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            names = [f"({c['c1']},{c['c2']})" for c in R["chunk"]]
            x = range(len(names))
            # 損失は 0 から始まらない軸なので、棒ではなく点(平均 ± 標準偏差)で描く
            axes[0].errorbar(list(x), [c["best_val_loss_mean"] for c in R["chunk"]],
                             yerr=[c["best_val_loss_std"] for c in R["chunk"]], color=COLORS["photon"], capsize=5,
                             marker="o", markersize=9, linestyle="none", label=L["photon"])
            for ref, col, key in ((t["vanilla_ref"], COLORS["vanilla"], "vanilla"), (t["block_ref"], COLORS["block"], "block")):
                axes[0].axhline(R["main"][key]["best_val_loss_mean"], color=col, linestyle=":", label=ref)
            axes[0].set_xticks(list(x), names); axes[0].set_ylabel(t["loss"]); axes[0].set_title(t["ch_t1"])
            vals = ([c["best_val_loss_mean"] for c in R["chunk"]]
                    + [R["main"][k]["best_val_loss_mean"] for k in ("vanilla", "block")])
            axes[0].set_xlim(-0.5, len(names) - 0.5)
            axes[0].set_ylim(min(vals) - 0.1, max(vals) + 0.15); axes[0].legend(frameon=False, loc="center right")
            axes[1].bar(x, [c["kv_rec_T4096"] * 4 for c in R["chunk"]], color=COLORS["photon_rec"], width=0.6)
            axes[1].axhline(R["kv_vanilla_T4096"] * 4, color=COLORS["vanilla"], linestyle=":", label=t["vanilla_ref"])
            axes[1].axhline(R["kv_block_T4096"] * 4, color=COLORS["block"], linestyle=":", label=t["block_ref"])
            axes[1].set_yscale("log"); axes[1].set_xticks(list(x), names); axes[1].set_ylabel(t["kvb"])
            axes[1].set_ylim(top=R["kv_vanilla_T4096"] * 4 * 4); axes[1].grid(axis="x", visible=False)
            axes[1].set_axisbelow(True); axes[1].set_title(t["ch_t2"]); axes[1].legend(frameon=False, loc="upper right")
            fig.tight_layout(); p = out_img / f"photon_chunk_sensitivity{sfx}.png"; fig.savefig(p, dpi=130)
            plt.close(fig); written.append(p)

        # 5. RecGen vs HierGen
        if R["recgen"]:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            al = list(R["recgen"].keys())
            w = 0.38
            for i, (mode, col) in enumerate((("hier", COLORS["photon_hier"]), ("rec", COLORS["photon_rec"]))):
                axes[0].bar([j + (i - 0.5) * w for j in range(len(al))], [R["recgen"][a][f"nll_{mode}"][0] for a in al],
                            yerr=[R["recgen"][a][f"nll_{mode}"][1] for a in al], width=w - 0.02, color=col,
                            capsize=4, label=L[f"photon_{mode}"])
            ticks = [f"α={a.replace('+sg', '')}" + (t["sg"] if a.endswith("+sg") else "") for a in al]
            axes[0].set_xticks(range(len(al)), ticks); axes[0].set_ylabel(t["nll"])
            axes[0].set_title(t["rg_t1"]); axes[0].legend(frameon=False, loc="lower right")
            for a in axes:
                a.grid(axis="x", visible=False); a.set_axisbelow(True)
            axes[1].bar(range(len(al)), [R["recgen"][a]["greedy_agree"][0] for a in al],
                        yerr=[R["recgen"][a]["greedy_agree"][1] for a in al], color=COLORS["photon_rec"],
                        width=0.5, capsize=4)
            axes[1].set_xticks(range(len(al)), ticks); axes[1].set_ylim(0, 1)
            axes[1].set_ylabel(t["agree"]); axes[1].set_title(t["rg_t2"])
            fig.tight_layout(); p = out_img / f"photon_recgen{sfx}.png"; fig.savefig(p, dpi=130); plt.close(fig)
            written.append(p)
    return written


def report(workdir: Path, out: Path | None, quick: bool) -> dict:
    R = aggregate(workdir, quick)
    json_dir = (out / "data") if out else ROOT / "docs" / "data"
    img_dir = (out / "img") if out else ROOT / "docs" / "img"
    json_dir.mkdir(parents=True, exist_ok=True)
    (json_dir / "photon_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in plot_all(R, img_dir):
        print("[report] wrote", p)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "bench", "report", "all"])
    ap.add_argument("--workdir", type=Path, default=ROOT / "checkpoints" / "photon")
    ap.add_argument("--out", type=Path, default=None, help="JSON と図の出力先(省略時は docs/)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--kind", choices=["vanilla", "block", "photon"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--c1", type=int, default=4)
    ap.add_argument("--c2", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--rec_stop_grad", action="store_true", help="再構成損失の目標側の勾配を止める")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        for s in a.seeds:
            train_one(a.kind, s, a.workdir, a.quick, a.c1, a.c2, a.alpha, a.threads, a.rec_stop_grad)
        return None
    if a.cmd == "all":
        for job in all_train_jobs(a.quick):
            train_one(workdir=a.workdir, quick=a.quick, threads=a.threads, **job)
    if a.cmd in ("bench", "all"):
        bench(a.workdir, a.quick, a.threads)
    if a.cmd in ("report", "all"):
        return report(a.workdir, a.out, a.quick)
    return None


if __name__ == "__main__":
    main()
