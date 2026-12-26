"""PHOTON・Block Transformer・通常の Transformer を、GPU で CPU 版より大きな規模で比べる。

CPU 版(scripts/photon_compare.py、約 140 万パラメータ・リポジトリの文書 11 万文字)の続き。
ここでは WikiText-103(raw)をバイト単位(語彙 256)で使い、約 2,000 万パラメータのモデルを文脈長 1,024 で学習する。

コーパス: WikiText-103 raw(Merity et al., 2016, arXiv:1609.07843。CC BY-SA 3.0)。
  入手元: https://wikitext.smerity.com/wikitext-103-raw-v1.zip(認証不要の公開ファイル)
  データ本体はリポジトリに入れない。展開したフォルダ(wiki.train.raw / wiki.valid.raw / wiki.test.raw)を --data_dir で渡す。
  学習 = wiki.train.raw、学習中の検証 = wiki.valid.raw、最後の評価 = wiki.valid.raw 全体と wiki.test.raw 全体(学習とは別のファイル)。

使い方(リポジトリの直下で。GPU が必要。--device cpu --quick で動作確認だけはできる):
  python scripts/photon_gpu.py prepare --data_dir <wikitext-103-raw のフォルダ>
  python scripts/photon_gpu.py train --kind photon --seed 0              # 途中から再開できる(checkpoints/ に定期保存)
  python scripts/photon_gpu.py train --kind photon --seed 0 --alpha 0.3 --rec_stop_grad
  python scripts/photon_gpu.py bench                                     # デコード速度・KV・ピークメモリ
  python scripts/photon_gpu.py analyze                                   # RecGen/HierGen・潰れの診断
  python scripts/photon_gpu.py report                                    # docs/data/photon_gpu_results.json と図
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

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from papers.photon import (
    ModelConfig,
    build_model,
    count_parameters,
    kv_elements_formula,
)

WORKDIR = ROOT / "checkpoints" / "photon_gpu"
SPLITS = {"train": "wiki.train.raw", "valid": "wiki.valid.raw", "test": "wiki.test.raw"}
DATA_URL = "https://wikitext.smerity.com/wikitext-103-raw-v1.zip"

# 学習の設定(3 モデル共通)。トークン数 = steps × batch × seq_len
FULL = {"seq_len": 1024, "batch": 16, "steps": 3000, "eval_every": 200, "eval_windows": 128, "lr": 1.5e-3,
        "warmup": 100, "weight_decay": 0.1, "ckpt_every": 500}
QUICK = {"seq_len": 64, "batch": 4, "steps": 6, "eval_every": 3, "eval_windows": 4, "lr": 1e-3, "warmup": 2,
         "weight_decay": 0.1, "ckpt_every": 3}
# 幅 384・ヘッド 6(ヘッド次元 64)・SwiGLU 1,024。層の総数を揃える: 通常 12 / Block 6+6 / PHOTON 3+3+3+3
FULL_MODEL = {"d_model": 320, "n_heads": 5, "d_ff": 864, "n_layers": 8, "n_block_layers": 4, "n_token_layers": 4,
              "n_enc1_layers": 2, "n_enc2_layers": 2, "n_dec2_layers": 2, "n_dec1_layers": 2, "max_pos": 16384}
QUICK_MODEL = {"d_model": 32, "n_heads": 2, "d_ff": 64, "n_layers": 4, "n_block_layers": 2, "n_token_layers": 2,
               "n_enc1_layers": 1, "n_enc2_layers": 1, "n_dec2_layers": 1, "n_dec1_layers": 1, "max_pos": 4096}
VOCAB = 256          # バイト単位


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------


def prepare(data_dir: Path, workdir: Path) -> dict:
    """raw テキストを UTF-8 のバイト列(uint8)として保存し、SHA-256 とバイト数を記録する。"""
    out = workdir / "data"
    out.mkdir(parents=True, exist_ok=True)
    info = {"source": DATA_URL, "license": "CC BY-SA 3.0", "unit": "UTF-8 byte (vocab 256)"}
    for split, fname in SPLITS.items():
        raw = (data_dir / fname).read_bytes()
        np.frombuffer(raw, dtype=np.uint8).tofile(out / f"{split}.bin")
        info[split] = {"file": fname, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        print(f"[prepare] {split}: {len(raw):,} bytes sha256={info[split]['sha256'][:12]}", flush=True)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return info


def load_split(workdir: Path, split: str, quick: bool = False) -> torch.Tensor:
    arr = np.fromfile(workdir / "data" / f"{split}.bin", dtype=np.uint8)
    if quick:
        arr = arr[:200_000]
    return torch.from_numpy(arr.astype(np.int64) if split != "train" else arr.copy())


def windows(data: torch.Tensor, seq_len: int, n: int | None = None) -> torch.Tensor:
    """重ならない窓 (n, seq_len)。n=None なら全部。"""
    m = len(data) // seq_len
    if n is not None:
        m = min(m, n)
    return data[:m * seq_len].view(m, seq_len).long()


def sample_batch(train: torch.Tensor, batch: int, seq_len: int, gen: torch.Generator) -> torch.Tensor:
    ix = torch.randint(0, len(train) - seq_len, (batch,), generator=gen, device=train.device)
    return train[ix[:, None] + torch.arange(seq_len, device=train.device)].long()


# ---------------------------------------------------------------------------
# 学習
# ---------------------------------------------------------------------------


def run_name(kind: str, seed: int, c1=4, c2=4, alpha=0.0, sg=False, r=2, dec2="self", tag="") -> str:
    if kind == "photon":
        name = f"photon_c{c1}x{c2}_a{alpha:g}{'sg' if sg else ''}_r{r}{'_enc' if dec2 == 'enc' else ''}_s{seed}"
    else:
        name = f"{kind}_s{seed}"
    return name + (f"_{tag}" if tag else "")


def make_cfg(quick: bool, c1=4, c2=4, alpha=0.0, sg=False, r=2, dec2="self") -> ModelConfig:
    return ModelConfig(vocab_size=VOCAB, c1=c1, c2=c2, alpha=alpha, rec_stop_grad=sg, r=r, dec2_input=dec2,
                       **(QUICK_MODEL if quick else FULL_MODEL))


def autocast(device: str):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast(
        device_type="cpu", enabled=False)


@torch.no_grad()
def evaluate(model, wins: torch.Tensor, device: str, chunk: int = 16) -> dict:
    """平均 NLL(nats / バイト)と再構成損失。wins は CPU 上の (n, T)。"""
    model.eval()
    tok, rec, n = 0.0, 0.0, 0
    for i in range(0, len(wins), chunk):
        x = wins[i:i + chunk].to(device)
        with autocast(device):
            _, parts = model.loss(x)
        tok += float(parts["token"]) * len(x)
        rec += float(parts.get("rec", 0.0)) * len(x)
        n += len(x)
    model.train()
    return {"val_loss": tok / n, "val_bpb": tok / n / math.log(2), "val_rec": rec / n}


def lr_at(step: int, hp: dict) -> float:
    """線形ウォームアップ → コサインで 1 割まで。"""
    if step < hp["warmup"]:
        return hp["lr"] * (step + 1) / hp["warmup"]
    p = (step - hp["warmup"]) / max(1, hp["steps"] - hp["warmup"])
    return hp["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train_one(kind: str, seed: int, workdir: Path, quick: bool, device: str, c1=4, c2=4, alpha=0.0, sg=False,
              r=2, dec2="self", steps: int | None = None, tag: str = "") -> dict:
    hp = dict(QUICK if quick else FULL)
    if steps:
        hp["steps"] = steps
    name = run_name(kind, seed, c1, c2, alpha, sg, r, dec2, tag)
    rdir = workdir / "runs"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / f"{name}.json").exists():
        print(f"[train] {name}: 完了済み(スキップ)", flush=True)
        return json.loads((rdir / f"{name}.json").read_text())
    train = load_split(workdir, "train", quick).to(device)
    val = windows(load_split(workdir, "valid", quick), hp["seq_len"], hp["eval_windows"])
    cfg = make_cfg(quick, c1, c2, alpha, sg, r, dec2)
    torch.manual_seed(seed)
    model = build_model(kind, cfg).to(device)
    gen = torch.Generator(device=device).manual_seed(1000 + seed)   # バッチの取り方もシードで固定
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"], betas=(0.9, 0.95),
                            fused=device == "cuda")
    ck = rdir / f"{name}.ckpt"
    start, curve, elapsed, tok_hist = 0, [], 0.0, []
    if ck.exists():                                   # 再開: モデル・最適化器・乱数の状態・学習曲線を戻す
        st = torch.load(ck, weights_only=False, map_location=device)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["gen"].cpu())                  # 乱数の状態は CPU のバイト列で渡す
        start, curve, elapsed, tok_hist = st["step"], st["curve"], st["elapsed"], st.get("tok_hist", [])
        print(f"[train] {name}: step {start} から再開", flush=True)
    model.train()
    t0 = time.perf_counter() - elapsed
    acc_tok, acc_rec, acc_n = 0.0, 0.0, 0
    for step in range(start, hp["steps"] + 1):
        is_eval = step % hp["eval_every"] == 0 or step == hp["steps"]
        if is_eval and (not curve or curve[-1]["step"] != step):
            ev = evaluate(model, val, device)
            if acc_n:
                ev.update(train_loss=acc_tok / acc_n, train_rec=acc_rec / acc_n)
            acc_tok, acc_rec, acc_n = 0.0, 0.0, 0
            curve.append({"step": step, "seconds": time.perf_counter() - t0, **ev})
            print(f"[train] {name} step {step} val={ev['val_loss']:.4f} ({ev['val_bpb']:.3f} bpb) "
                  f"rec={ev['val_rec']:.4f} {curve[-1]['seconds']:.0f}s", flush=True)
        if step == hp["steps"]:
            break
        if step > start and step % hp["ckpt_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "step": step,
                        "curve": curve, "elapsed": time.perf_counter() - t0, "tok_hist": tok_hist}, ck)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, hp)
        x = sample_batch(train, hp["batch"], hp["seq_len"], gen)
        with autocast(device):
            loss, parts = model.loss(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):                 # 勾配が壊れたまま黙って学習を続けない
            raise RuntimeError(f"{name} step={step}: 勾配のノルムが有限ではありません ({gnorm})")
        opt.step()
        if step % 50 == 0:
            acc_tok += float(parts["token"])
            acc_rec += float(parts.get("rec", 0.0))
            acc_n += 1
    seconds = time.perf_counter() - t0
    res = {"name": name, "kind": kind, "seed": seed, "c1": c1, "c2": c2, "alpha": alpha, "rec_stop_grad": sg,
           "r": r, "dec2_input": dec2, "tag": tag, "params": count_parameters(model), "train_seconds": seconds,
           "tokens_seen": hp["steps"] * hp["batch"] * hp["seq_len"], "curve": curve, "final": curve[-1],
           "hparams": hp, "model": cfg.__dict__, "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
           "torch": torch.__version__,
           "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else None}
    # 最後の評価: 検証データ全体とテストデータ全体(学習中の検証は先頭の一部だけ)
    for split in ("valid", "test"):
        res[f"full_{split}"] = evaluate(model, windows(load_split(workdir, split, quick), hp["seq_len"]), device)
    torch.save(model.state_dict(), rdir / f"{name}.pt")
    (rdir / f"{name}.json").write_text(json.dumps(res, indent=1))
    ck.unlink(missing_ok=True)
    print(f"[train] {name} params={res['params']:,} valid={res['full_valid']['val_bpb']:.4f} bpb "
          f"test={res['full_test']['val_bpb']:.4f} bpb ({seconds / 60:.1f} min)", flush=True)
    return res


def load_model(workdir: Path, run: dict, device: str, dtype=torch.bfloat16):
    cfg = ModelConfig(**run["model"])
    model = build_model(run["kind"], cfg)
    model.load_state_dict(torch.load(workdir / "runs" / f"{run['name']}.pt", weights_only=True, map_location="cpu"))
    return model.to(device=device, dtype=dtype).eval()


def probe(device: str, steps: int = 20) -> None:
    """学習 1 ステップの時間とピークメモリを測る(設定を決めるための下見)。"""
    hp = FULL
    for kind in ("vanilla", "block", "photon"):
        torch.cuda.reset_peak_memory_stats()
        model = build_model(kind, make_cfg(False)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
        x = torch.randint(0, VOCAB, (hp["batch"], hp["seq_len"]), device=device)
        for i in range(steps + 3):
            if i == 3:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            with autocast(device):
                loss, _ = model.loss(x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / steps
        print(f"[probe] {kind}: params={count_parameters(model):,} {dt * 1000:.0f} ms/step "
              f"{hp['batch'] * hp['seq_len'] / dt:,.0f} tok/s peak={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
              flush=True)
        del model, opt


# ---------------------------------------------------------------------------
# 測定: デコード速度・KV キャッシュ・ピークメモリ(bf16 の推論)
# ---------------------------------------------------------------------------

VARIANTS = [("vanilla", None), ("block", None), ("photon", "hier"), ("photon", "rec")]
MAIN = {"vanilla": "vanilla_s0", "block": "block_s0", "photon": "photon_c4x4_a0_r2_s0"}
CHUNK_RUNS = {(2, 2): "photon_c2x2_a0_r2_s0", (4, 4): "photon_c4x4_a0_r2_s0", (8, 4): "photon_c8x4_a0_r2_s0"}


def variant_label(kind, mode):
    return kind if mode is None else f"photon_{mode}"


def load_runs(workdir: Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted((workdir / "runs").glob("*.json"))}


def gpu_time_decode(model, P: int, n_new: int, B: int, repeats: int, mode, device: str) -> dict:
    """prefill の後、n_new トークンを貪欲法で生成する時間を測る。CUDA の同期は papers/photon.py の _now() が入れる。"""
    prompt = torch.randint(0, VOCAB, (B, P), generator=torch.Generator().manual_seed(0)).to(device)
    kw = {"mode": mode} if mode else {}
    model.decode(prompt[:, :min(P, 64)], 8, **kw)            # 暖機 1: カーネルの初回起動
    model.decode(prompt, 4, **kw)                            # 暖機 2: 同じ大きさのメモリ確保
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() if device == "cuda" else 0
    rates, prefill, stats = [], [], None
    for _ in range(repeats):
        tm = {}
        _, _, stats = model.decode(prompt, n_new, timings=tm, **kw)
        rates.append(B * n_new / tm["decode_s"])
        prefill.append(tm["prefill_s"])
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    return {"tokens_per_s_mean": statistics.mean(rates),
            "tokens_per_s_std": statistics.stdev(rates) if len(rates) > 1 else 0.0, "tokens_per_s_all": rates,
            "prefill_s_mean": statistics.mean(prefill), "measured_global_kv": stats["global_kv"],
            "measured_local_kv_peak": stats["local_kv_peak"], "measured_global_kv_bytes": stats["global_kv_bytes"],
            "peak_extra_mib": (peak - base) / 2 ** 20}


def bench(workdir: Path, quick: bool, device: str) -> dict:
    runs = load_runs(workdir)
    res = {"torch": torch.__version__, "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
           "dtype": "bfloat16"}
    models = {k: load_model(workdir, runs[v], device) for k, v in MAIN.items()}
    cfg = models["vanilla"].cfg
    grid = {1: [64, 128], 4: [64]} if quick else {1: [512, 2048, 8192], 16: [512, 2048, 8192], 64: [512, 2048, 8192]}
    n_new, repeats = (16, 2) if quick else (128, 3)
    tp = []
    for B, plist in grid.items():
        for P in plist:
            for kind, mode in VARIANTS:
                th = kv_elements_formula(kind, cfg, P + n_new, B, mode or "rec")
                row = {"variant": variant_label(kind, mode), "batch": B, "prompt_len": P, "n_new": n_new,
                       "theory_global_kv": th["global_kv"], "theory_local_kv_peak": th["local_kv_peak"]}
                try:
                    row.update(gpu_time_decode(models[kind], P, n_new, B, repeats, mode, device))
                    row["kv_match"] = (row["measured_global_kv"] == th["global_kv"]
                                       and row["measured_local_kv_peak"] == th["local_kv_peak"])
                except torch.cuda.OutOfMemoryError:
                    row["oom"] = True
                    torch.cuda.empty_cache()
                tp.append(row)
                msg = ("OOM" if row.get("oom") else f"{row['tokens_per_s_mean']:9.1f}±{row['tokens_per_s_std']:.1f} "
                       f"tok/s KV={row['measured_global_kv']:,} match={row['kv_match']} "
                       f"peak+={row['peak_extra_mib']:.0f}MiB")
                print(f"[bench] B={B} P={P} {row['variant']:<12} {msg}", flush=True)
    res["throughput"] = tp
    Ts = [2 ** k for k in range(8, 15)]
    res["kv_theory_T"] = Ts
    res["kv_theory_curve"] = {variant_label(k, m): [kv_elements_formula(k, cfg, T, 1, m or "rec")["total"]
                                                     for T in Ts] for k, m in VARIANTS}
    # チャンク長の感度(PHOTON、RecGen)
    chunk = []
    Pc = 128 if quick else 2048
    for (c1, c2), name in CHUNK_RUNS.items():
        if name not in runs:
            continue
        m = load_model(workdir, runs[name], device)
        row = {"c1": c1, "c2": c2, "name": name, "P": Pc,
               "kv_rec_T8192": kv_elements_formula("photon", m.cfg, 8192, 1, "rec")["total"],
               "kv_hier_T8192": kv_elements_formula("photon", m.cfg, 8192, 1, "hier")["total"]}
        for B in (1, 16):
            r = gpu_time_decode(m, Pc, n_new, B, repeats, "rec", device)
            row[f"tps_B{B}"], row[f"tps_B{B}_std"] = r["tokens_per_s_mean"], r["tokens_per_s_std"]
        chunk.append(row)
        print(f"[bench] chunk {row}", flush=True)
    res["chunk"] = chunk
    res["kv_vanilla_T8192"] = kv_elements_formula("vanilla", cfg, 8192)["total"]
    res["kv_block_T8192"] = kv_elements_formula("block", cfg, 8192)["total"]
    (workdir / "bench.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------
# 分析: RecGen と HierGen・再構成損失の潰れ・大域文脈の寄与(fp32)
# ---------------------------------------------------------------------------


def _swap_delta(model, xs: torch.Tensor, attr: str) -> tuple[float, float]:
    """大域スタック(attr)への入力を、バッチ内の別の系列のものと入れ替えたときの NLL の増加。"""
    with torch.no_grad():
        base = float(F.cross_entropy(model(xs).flatten(0, 1), xs.flatten()))
        stack = getattr(model, attr)
        orig = stack.forward
        perm = torch.roll(torch.arange(xs.size(0), device=xs.device), 1)
        stack.forward = lambda inp, *a, **k: orig(inp[perm], *a, **k)
        try:
            lg = model(xs)
        finally:
            stack.forward = orig
    return base, float(F.cross_entropy(lg.flatten(0, 1), xs.flatten())) - base


@torch.no_grad()
def analyze(workdir: Path, quick: bool, device: str) -> dict:
    runs = load_runs(workdir)
    seq = 64 if quick else 1024
    val = windows(load_split(workdir, "valid", quick), seq).to(device)
    n_win, pl, gl = (4, 16, 16) if quick else (32, 128, 128)
    out = {}
    for name, run in runs.items():
        m = load_model(workdir, run, device, torch.float32)
        r = {}
        xs = val[:16]
        if run["kind"] == "photon":
            _, X1, Xhat1 = m.forward_with_states(xs)
            Xn = F.normalize(X1.reshape(-1, X1.size(-1)), dim=-1)
            r["x1_mean_cos"] = float((Xn @ Xn.T).mean())                 # 1 に近いほど、どの位置でも同じベクトル
            r["rec_1mcos"] = float((1 - F.cosine_similarity(Xhat1, X1, dim=-1)).mean())
            r["base_nll"], r["global_swap_delta_nll"] = _swap_delta(m, xs, "encoder2")
            if run["dec2_input"] == "self":
                x = val[:n_win, :pl + 3 * gl]
                prompt, rest = x[:, :pl], x[:, pl:]
                for mode in ("hier", "rec"):
                    _, logits, _ = m.decode(prompt, rest.size(1), forced=rest, mode=mode)
                    r[f"nll_{mode}"] = float(F.cross_entropy(logits.flatten(0, 1), rest.flatten()))
                gh, _, _ = m.decode(val[:16, :pl], gl, mode="hier")
                gr, _, _ = m.decode(val[:16, :pl], gl, mode="rec")
                r["greedy_agree"] = float((gh == gr).float().mean())
        elif run["kind"] == "block":
            r["base_nll"], r["global_swap_delta_nll"] = _swap_delta(m, xs, "block_dec")
        out[name] = r
        print(f"[analyze] {name} {r}", flush=True)
    # 生成例(貪欲法、検証データの先頭 128 バイトに続けて 192 バイト)
    prompt = val[:1, :128]
    def dec(t):
        return bytes(t.tolist()).decode("utf-8", errors="replace")

    samples = {"prompt": dec(prompt[0])}
    for kind, mode in VARIANTS:
        m = load_model(workdir, runs[MAIN[kind]], device, torch.float32)
        kw = {"mode": mode} if mode else {}
        samples[variant_label(kind, mode)] = dec(m.generate(prompt, 32 if quick else 192, **kw)[0, 128:])
    res = {"runs": out, "samples": samples, "n_windows": n_win, "prompt_len": pl, "forced_len": 3 * gl,
           "greedy_len": gl}
    (workdir / "analyze.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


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
ABLATIONS = {"photon_c4x4_a0_r2_s0": ("α=0(既定)", "α=0 (default)"),
             "photon_c4x4_a0.3_r2_s0": ("α=0.3", "α=0.3"),
             "photon_c4x4_a0_r2_enc_s0": ("G(2) の入力 = X(1)", "G(2) input = X(1)")}


def aggregate(workdir: Path) -> dict:
    runs = load_runs(workdir)
    b = json.loads((workdir / "bench.json").read_text())
    an = json.loads((workdir / "analyze.json").read_text())
    info = json.loads((workdir / "data" / "info.json").read_text())
    slim = {k: {kk: v.get(kk) for kk in ("kind", "c1", "c2", "alpha", "rec_stop_grad", "r", "dec2_input", "params",
                                          "train_seconds", "tokens_seen", "final", "full_valid", "full_test",
                                          "peak_mem_gib", "curve")} for k, v in runs.items()}
    any_run = next(iter(runs.values()))
    return {"note": "簡易版: 約 1,000 万パラメータ・1 シード・各 3,000 ステップ(約 4,900 万バイト)。"
                    "論文(6億〜12億パラメータ・Pile・H200)の数値の再現ではない。1 シードなので誤差は出せない。",
            "corpus": info, "hparams": any_run["hparams"], "model_base": FULL_MODEL, "device": any_run["device"],
            "torch": any_run["torch"], "runs": slim, "main": MAIN, "bench": b, "analyze": an,
            "total_train_minutes": sum(v["train_seconds"] for v in runs.values()) / 60,
            # 速度の測り直し(別プロセス)。あれば載せる。GPU の B=1 のデコードは CPU 側の起動待ちに左右され、ばらつきが大きい
            "speed_recheck": (json.loads((workdir / "recheck.json").read_text(encoding="utf-8"))
                              if (workdir / "recheck.json").exists() else None)}


def plot_all(R: dict, out_img: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2})
    T = {
        "ja": {"curve_t": "検証損失の学習曲線(WikiText-103、1 シード)", "step": "学習ステップ(1 ステップ = 16,384 バイト)",
               "bpb": "検証損失(bits / バイト)", "test_bpb": "テスト損失(bits / バイト)", "mem_t": "生成時の KV キャッシュ(1 系列あたり、bf16)",
               "ctx": "文脈長(プロンプト + 生成のトークン数)", "mem": "KV キャッシュ(バイト)",
               "theory": "線 = 理論式、点 = 実測(GPU)", "tp_t": "GPU でのデコード速度(B={b}、3 回の平均 ± 標準偏差)",
               "tps": "トークン / 秒", "prompt": "プロンプト長", "oom": "×: メモリ不足",
               "ch_t1": "チャンク長とテスト損失(テスト全体)", "ch_t2": "チャンク長と KV(T=8192、RecGen)",
               "ch_t3": "チャンク長とデコード速度(RecGen、P=2048)", "kvb": "KV キャッシュ(バイト、対数軸)",
               "rec_t": "再構成損失 L_rec(1 − cos、検証)", "rec": "L_rec", "ab_t": "推測箇所の振り(検証損失)",
               "vanilla_ref": "通常の Transformer", "block_ref": "Block Transformer"},
        "en": {"curve_t": "Validation loss (WikiText-103, 1 seed)", "step": "training step (1 step = 16,384 bytes)",
               "bpb": "validation loss (bits / byte)", "test_bpb": "test loss (bits / byte)", "mem_t": "KV cache during generation (per sequence, bf16)",
               "ctx": "context length (prompt + generated tokens)", "mem": "KV cache (bytes)",
               "theory": "lines = formula, dots = measured (GPU)", "tp_t": "GPU decode throughput (B={b}, mean ± std of 3 runs)",
               "tps": "tokens / s", "prompt": "prompt length", "oom": "×: out of memory",
               "ch_t1": "Chunk lengths vs. test loss (full test set)", "ch_t2": "Chunk lengths vs. KV (T=8192, RecGen)",
               "ch_t3": "Chunk lengths vs. decode speed (RecGen, P=2048)", "kvb": "KV cache (bytes, log scale)",
               "rec_t": "Reconstruction loss L_rec (1 − cos, validation)", "rec": "L_rec",
               "ab_t": "Varying inferred details (validation loss)",
               "vanilla_ref": "Vanilla Transformer", "block_ref": "Block Transformer"},
    }
    runs, b, written = R["runs"], R["bench"], []
    for lang in ("ja", "en"):
        t, L = T[lang], LABELS[lang]
        d = out_img if lang == "ja" else out_img / "en"
        d.mkdir(parents=True, exist_ok=True)

        def save(fig, name, d=d):
            p = d / name
            fig.tight_layout()
            fig.savefig(p, dpi=130)
            plt.close(fig)
            written.append(p)

        # 1. 学習曲線(主の 3 モデル + 推測箇所の振り)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        for kind, name in R["main"].items():
            c = runs[name]["curve"]
            axes[0].plot([x["step"] for x in c], [x["val_bpb"] for x in c], color=COLORS[kind],
                         label=f"{L[kind]} ({runs[name]['params'] / 1e6:.1f}M)")
        styles = ["-", "--", ":"]
        for i, (name, lab) in enumerate(ABLATIONS.items()):
            if name in runs:
                c = runs[name]["curve"]
                axes[1].plot([x["step"] for x in c], [x["val_bpb"] for x in c], color=COLORS["photon"],
                             linestyle=styles[i], label=lab[0 if lang == "ja" else 1])
        c = runs[R["main"]["block"]]["curve"]
        axes[1].plot([x["step"] for x in c], [x["val_bpb"] for x in c], color=COLORS["block"], alpha=0.6,
                     label=t["block_ref"])
        lo = min(x["val_bpb"] for r in runs.values() for x in r["curve"])
        for ax, title in zip(axes, (t["curve_t"], t["ab_t"])):
            ax.set_xlabel(t["step"]); ax.set_ylabel(t["bpb"]); ax.set_title(title)
            ax.set_ylim(lo - 0.1, lo + 2.0); ax.legend(frameon=False)
        save(fig, "photon_gpu_learning_curves.png")

        # 2. KV メモリ(理論 + 実測)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        Ts = b["kv_theory_T"]
        for v, ys in b["kv_theory_curve"].items():
            ax.plot(Ts, [y * 2 for y in ys], color=COLORS[v], label=L[v], linestyle="--" if v == "photon_hier" else "-")
            pts = [r for r in b["throughput"] if r["variant"] == v and r["batch"] == 1 and not r.get("oom")]
            ax.scatter([r["prompt_len"] + r["n_new"] for r in pts],
                       [(r["measured_global_kv"] + r["measured_local_kv_peak"]) * 2 for r in pts],
                       color=COLORS[v], s=64, zorder=3, edgecolor="white", linewidth=2)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(t["ctx"]); ax.set_ylabel(t["mem"]); ax.set_title(t["mem_t"])
        ax.text(0.02, 0.97, t["theory"], transform=ax.transAxes, va="top", fontsize=9, color="#666666")
        ax.legend(frameon=False, loc="lower right")
        save(fig, "photon_gpu_kv_memory.png")

        # 3. スループット
        bs = sorted({r["batch"] for r in b["throughput"]})
        fig, axes = plt.subplots(1, len(bs), figsize=(5.2 * len(bs), 4.2), squeeze=False)
        for ax, bb in zip(axes[0], bs):
            for v in ("vanilla", "block", "photon_hier", "photon_rec"):
                pts = sorted([r for r in b["throughput"] if r["variant"] == v and r["batch"] == bb],
                             key=lambda r: r["prompt_len"])
                ok = [r for r in pts if not r.get("oom")]
                ax.errorbar([r["prompt_len"] for r in ok], [r["tokens_per_s_mean"] for r in ok],
                            yerr=[r["tokens_per_s_std"] for r in ok], color=COLORS[v], label=L[v], marker="o",
                            markersize=7, capsize=4, linestyle="--" if v == "photon_hier" else "-")
                for r in pts:
                    if r.get("oom"):
                        ax.scatter([r["prompt_len"]], [0], marker="x", color=COLORS[v], s=80, zorder=4)
            ax.set_xscale("log", base=2); ax.set_xlabel(t["prompt"]); ax.set_ylabel(t["tps"])
            ax.set_title(t["tp_t"].format(b=bb)); ax.set_ylim(bottom=0)
            if any(r.get("oom") and r["batch"] == bb for r in b["throughput"]):
                ax.text(0.02, 0.97, t["oom"], transform=ax.transAxes, va="top", fontsize=9, color="#666666")
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        p = d / "photon_gpu_throughput.png"; fig.savefig(p, dpi=130); plt.close(fig); written.append(p)

        # 4. チャンク長の感度
        if b["chunk"]:
            ch = b["chunk"]
            names = [f"({c['c1']},{c['c2']})" for c in ch]
            x = list(range(len(names)))
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
            axes[0].plot(x, [runs[c["name"]]["full_test"]["val_bpb"] for c in ch], color=COLORS["photon"],
                         marker="o", markersize=9, linestyle="none", label=L["photon"])
            for key in ("vanilla", "block"):
                axes[0].axhline(runs[R["main"][key]]["full_test"]["val_bpb"], color=COLORS[key], linestyle=":",
                                label=t[f"{key}_ref"])
            axes[0].set_xticks(x, names); axes[0].set_xlim(-0.5, len(x) - 0.5); axes[0].set_ylabel(t["test_bpb"])
            axes[0].set_title(t["ch_t1"]); axes[0].legend(frameon=False)
            axes[1].bar(x, [c["kv_rec_T8192"] * 2 for c in ch], color=COLORS["photon_rec"], width=0.6)
            axes[1].axhline(b["kv_vanilla_T8192"] * 2, color=COLORS["vanilla"], linestyle=":", label=t["vanilla_ref"])
            axes[1].axhline(b["kv_block_T8192"] * 2, color=COLORS["block"], linestyle=":", label=t["block_ref"])
            axes[1].set_yscale("log"); axes[1].set_xticks(x, names); axes[1].set_ylabel(t["kvb"])
            axes[1].set_ylim(top=b["kv_vanilla_T8192"] * 2 * 6)
            axes[1].set_title(t["ch_t2"]); axes[1].legend(frameon=False); axes[1].grid(axis="x", visible=False)
            w = 0.38
            for i, bb in enumerate((1, 16)):
                axes[2].bar([j + (i - 0.5) * w for j in x], [c[f"tps_B{bb}"] for c in ch], width=w - 0.02,
                            yerr=[c[f"tps_B{bb}_std"] for c in ch], capsize=4,
                            color=COLORS["photon_rec"], alpha=0.55 if bb == 1 else 1.0, label=f"B={bb}")
            axes[2].set_xticks(x, names); axes[2].set_ylabel(t["tps"]); axes[2].set_title(t["ch_t3"])
            axes[2].legend(frameon=False); axes[2].grid(axis="x", visible=False)
            save(fig, "photon_gpu_chunk_sensitivity.png")

        # 5. 再構成損失の推移
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for i, (name, lab) in enumerate(ABLATIONS.items()):
            if name in runs:
                c = runs[name]["curve"]
                ax.plot([x["step"] for x in c], [x["val_rec"] for x in c], color=COLORS["photon"],
                        linestyle=styles[i], label=lab[0 if lang == "ja" else 1])
        ax.set_xlabel(t["step"]); ax.set_ylabel(t["rec"]); ax.set_title(t["rec_t"]); ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        save(fig, "photon_gpu_reconstruction.png")
    return written


def report(workdir: Path, out: Path | None, quick: bool) -> dict:
    R = aggregate(workdir)
    json_dir = (out / "data") if out else ROOT / "docs" / "data"
    img_dir = (out / "img") if out else ROOT / "docs" / "img"
    json_dir.mkdir(parents=True, exist_ok=True)
    (json_dir / "photon_gpu_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in plot_all(R, img_dir):
        print("[report] wrote", p)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "probe", "train", "bench", "analyze", "report"])
    ap.add_argument("--workdir", type=Path, default=WORKDIR)
    ap.add_argument("--data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="JSON と図の出力先(省略時は docs/)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--kind", choices=["vanilla", "block", "photon"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c1", type=int, default=4)
    ap.add_argument("--c2", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--rec_stop_grad", action="store_true")
    ap.add_argument("--r", type=int, default=2)
    ap.add_argument("--dec2_input", choices=["self", "enc"], default="self")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        return prepare(a.data_dir, a.workdir)
    if a.cmd == "probe":
        return probe(a.device)
    if a.cmd == "train":
        return train_one(a.kind, a.seed, a.workdir, a.quick, a.device, a.c1, a.c2, a.alpha, a.rec_stop_grad, a.r,
                         a.dec2_input, a.steps, a.tag)
    if a.cmd == "bench":
        return bench(a.workdir, a.quick, a.device)
    if a.cmd == "analyze":
        return analyze(a.workdir, a.quick, a.device)
    return report(a.workdir, a.out, a.quick)


if __name__ == "__main__":
    main()
