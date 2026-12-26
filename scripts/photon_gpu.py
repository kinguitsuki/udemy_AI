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
複数シード・長め学習(2 回目の実験):
  python scripts/photon_gpu.py train --kind photon --dec2_input enc --seed 1 --steps 4000 --tag 4k
  python scripts/photon_gpu.py genbench --tag 4k --proc 0                # 別プロセスで 3 回(--proc 0,1,2)
  python scripts/photon_gpu.py genquality --tag 4k --seeds 0 1 2         # 生成手順ごとの NLL・一致率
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
            if run["dec2_input"] == "self":              # "enc" の生成は genquality で測る(2 回目の実験)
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
# 2 回目の実験: dec2_input="enc" の生成・速度・KV と、複数シード
# ---------------------------------------------------------------------------

# (モデルの鍵, 生成手順)。photon_enc は層 2 デコーダの入力 = エンコーダ側 X^(1) の版
GEN_VARIANTS = [("vanilla", None), ("block", None), ("photon", "hier"), ("photon", "rec"),
                ("photon_enc", "hier"), ("photon_enc", "rec"), ("photon_enc", "rec_win")]
MODEL_KEYS = {"vanilla": ("vanilla", "self"), "block": ("block", "self"), "photon": ("photon", "self"),
              "photon_enc": ("photon", "enc")}


def main_names(seed: int, tag: str) -> dict:
    """4 つの主要モデルの実行名。"""
    return {k: run_name(kind, seed, dec2=dec2, tag=tag) for k, (kind, dec2) in MODEL_KEYS.items()}


def gen_label(key, mode):
    return key if mode is None else f"{key}_{mode}"


def genbench(workdir: Path, quick: bool, device: str, tag: str, proc: int, seed: int = 0) -> dict:
    """デコード速度と KV(実測と式)を、7 通りの生成で測る。1 回の呼び出し = 1 プロセスぶん。

    再現性を見るため、別のプロセスで --proc 0,1,2 と 3 回呼ぶ。プロセスごとに測る順番をずらす(順番の影響を減らす)。
    各点: 暖機 2 回(短い入力・同じ大きさの入力)→ 3 回測定。時刻の前に CUDA を同期する(papers/photon.py の _now)。
    """
    runs = load_runs(workdir)
    names = main_names(seed, tag)
    models = {k: load_model(workdir, runs[v], device) for k, v in names.items()}
    if quick:
        grid, n_new, repeats = [(1, 64), (2, 64)], 16, 2
    else:
        grid = [(1, 512), (1, 2048), (1, 8192), (16, 512), (16, 2048), (16, 8192), (64, 512), (64, 2048), (64, 8192)]
        n_new, repeats = 128, 3
    order = GEN_VARIANTS[proc % len(GEN_VARIANTS):] + GEN_VARIANTS[:proc % len(GEN_VARIANTS)]
    rows = []
    for B, P in grid:
        for key, mode in order:
            m = models[key]
            kind = MODEL_KEYS[key][0]
            th = kv_elements_formula(kind, m.cfg, P + n_new, B, mode or "rec")
            row = {"variant": gen_label(key, mode), "batch": B, "prompt_len": P, "n_new": n_new, "proc": proc,
                   "theory_global_kv": th["global_kv"], "theory_local_kv_peak": th["local_kv_peak"]}
            if key == "vanilla" and B * P >= 64 * 8192 and not quick:
                # 1 回目の測定で、ピークメモリの増分が 14.4 GiB(GPU 8 GB を超え、共有メモリにあふれた)。速度比較に使えないので測らない
                row["skipped"] = "exceeds 8 GB GPU memory (first run: +14.4 GiB peak)"
            else:
                try:
                    row.update(gpu_time_decode(m, P, n_new, B, repeats, mode, device))
                    row["kv_match"] = (row["measured_global_kv"] == th["global_kv"]
                                       and row["measured_local_kv_peak"] == th["local_kv_peak"])
                except torch.cuda.OutOfMemoryError:
                    row["oom"] = True
                    torch.cuda.empty_cache()
            rows.append(row)
            msg = row.get("skipped") or ("OOM" if row.get("oom") else
                                         f"{row['tokens_per_s_mean']:9.1f}±{row['tokens_per_s_std']:.1f} tok/s "
                                         f"KV={row['measured_global_kv']:,}+{row['measured_local_kv_peak']:,} "
                                         f"match={row['kv_match']}")
            print(f"[genbench p{proc}] B={B} P={P} {row['variant']:<20} {msg}", flush=True)
    res = {"proc": proc, "seed": seed, "tag": tag, "torch": torch.__version__,
           "device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "dtype": "bfloat16",
           "repeats": repeats, "warmup": 2, "rows": rows,
           "kv_T": [2 ** k for k in range(8, 15)],
           "kv_curve": {gen_label(k, md): [kv_elements_formula(MODEL_KEYS[k][0], models[k].cfg, T, 1, md or "rec")["total"]
                                           for T in [2 ** k2 for k2 in range(8, 15)]] for k, md in GEN_VARIANTS}}
    (workdir / f"genbench_{tag}_p{proc}.json").write_text(json.dumps(res, indent=1))
    return res


@torch.no_grad()
def genquality(workdir: Path, quick: bool, device: str, tag: str, seeds: list[int]) -> dict:
    """生成手順ごとの NLL(強制トークン)と、貪欲生成の一致率(fp32)。

    検証データの n_win 窓で、先頭 pl バイトをプロンプト、続く fl バイトを強制トークンとして与え、
    各手順のロジットの NLL を測る。教師強制(一括の forward)の同じ範囲の NLL も並べる(HierGen はこれと一致するはず)。
    """
    runs = load_runs(workdir)
    seq = 64 if quick else 1024
    val = windows(load_split(workdir, "valid", quick), seq).to(device)
    n_win, pl, fl, gl = (4, 16, 32, 16) if quick else (32, 128, 384, 128)
    x = val[:n_win, :pl + fl]
    prompt, rest = x[:, :pl], x[:, pl:]
    out = {}
    for seed in seeds:
        for key in ("photon", "photon_enc"):
            name = main_names(seed, tag)[key]
            if name not in runs:
                continue
            m = load_model(workdir, runs[name], device, torch.float32)
            full = m(x)[:, pl:]
            r = {"seed": seed, "key": key, "nll_teacher": float(F.cross_entropy(full.flatten(0, 1), rest.flatten()))}
            modes = ["hier", "rec"] + (["rec_win"] if key == "photon_enc" else [])
            greedy = {}
            for mode in modes:
                _, logits, _ = m.decode(prompt, fl, forced=rest, mode=mode)
                r[f"nll_{mode}"] = float(F.cross_entropy(logits.flatten(0, 1), rest.flatten()))
                if mode == "hier":
                    r["hier_vs_teacher_max_abs_logit_diff"] = float((logits - full).abs().max())
                greedy[mode], _, _ = m.decode(val[:16, :pl], gl, mode=mode)
            for mode in modes[1:]:
                r[f"greedy_agree_{mode}_vs_hier"] = float((greedy[mode] == greedy["hier"]).float().mean())
            out[name] = r
            print(f"[genquality] {name} {r}", flush=True)
    # 生成例(seed の最初、HierGen / RecGen / rec_win、貪欲法)
    def dec(t):
        return bytes(t.tolist()).decode("utf-8", errors="replace")

    samples = {"prompt": dec(val[0, :128])}
    name = main_names(seeds[0], tag)["photon_enc"]
    if name in runs:
        m = load_model(workdir, runs[name], device, torch.float32)
        for mode in ("hier", "rec", "rec_win"):
            samples[f"photon_enc_{mode}"] = dec(m.generate(val[:1, :128], 32 if quick else 192, mode=mode)[0, 128:])
    res = {"runs": out, "samples": samples, "n_windows": n_win, "prompt_len": pl, "forced_len": fl, "greedy_len": gl,
           "greedy_windows": 16}
    (workdir / f"genquality_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def seed_summary(runs: dict, tag: str) -> dict:
    """主要 4 モデルの、シードをまたいだテスト/検証 bits/バイト(平均・標準偏差・範囲)。"""
    out = {}
    for key, (kind, dec2) in MODEL_KEYS.items():
        rs = [r for r in runs.values() if r.get("tag") == tag and r["kind"] == kind
              and (kind != "photon" or (r.get("dec2_input") == dec2 and r["c1"] == 4 and r["c2"] == 4
                                        and not r["alpha"]))]
        if not rs:
            continue
        rs.sort(key=lambda r: r["seed"])
        d = {"seeds": [r["seed"] for r in rs], "n": len(rs), "steps": rs[0]["hparams"]["steps"],
             "params": rs[0]["params"], "train_minutes": [r["train_seconds"] / 60 for r in rs]}
        for split in ("test", "valid"):
            v = [r[f"full_{split}"]["val_bpb"] for r in rs]
            d[split] = {"values": v, "mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else None,
                        "min": min(v), "max": max(v)}
        out[key] = d
    return out


def genbench_summary(workdir: Path, tag: str) -> dict | None:
    """別プロセスの genbench をまとめる。各点: プロセスごとの平均の、平均と範囲。"""
    files = sorted(workdir.glob(f"genbench_{tag}_p*.json"))
    if not files:
        return None
    procs = [json.loads(f.read_text()) for f in files]
    table = {}
    for pr in procs:
        for r in pr["rows"]:
            k = (r["variant"], r["batch"], r["prompt_len"])
            t = table.setdefault(k, {"variant": r["variant"], "batch": r["batch"], "prompt_len": r["prompt_len"],
                                     "n_new": r["n_new"], "theory_global_kv": r["theory_global_kv"],
                                     "theory_local_kv_peak": r["theory_local_kv_peak"], "proc_means": [],
                                     "kv_match": [], "measured_global_kv": None, "measured_local_kv_peak": None,
                                     "peak_extra_mib": []})
            if r.get("skipped"):
                t["skipped"] = r["skipped"]
                continue
            if r.get("oom"):
                t["oom"] = True
                continue
            t["proc_means"].append(r["tokens_per_s_mean"])
            t["kv_match"].append(r["kv_match"])
            t["measured_global_kv"], t["measured_local_kv_peak"] = r["measured_global_kv"], r["measured_local_kv_peak"]
            t["peak_extra_mib"].append(r["peak_extra_mib"])
    rows = []
    for t in table.values():
        pm = t["proc_means"]
        if pm:
            t.update(tps_mean=statistics.mean(pm), tps_min=min(pm), tps_max=max(pm), kv_match=all(t["kv_match"]))
        rows.append(t)
    return {"n_procs": len(procs), "repeats": procs[0]["repeats"], "rows": rows, "kv_T": procs[0]["kv_T"],
            "kv_curve": procs[0]["kv_curve"], "device": procs[0]["device"], "torch": procs[0]["torch"]}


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
    slim = {k: {kk: v.get(kk) for kk in ("kind", "seed", "tag", "c1", "c2", "alpha", "rec_stop_grad", "r", "dec2_input", "params",
                                          "train_seconds", "tokens_seen", "final", "full_valid", "full_test",
                                          "peak_mem_gib", "curve")} for k, v in runs.items()}
    any_run = next(iter(runs.values()))
    return {"note": "簡易版: 約 1,000 万パラメータ。1 回目(runs のうち tag なし)は 1 シード・各 3,000 ステップ。"
                    "2 回目(tag='4k'、second)は主要 4 モデル × 3 シード × 4,000 ステップ。"
                    "論文(6億〜12億パラメータ・Pile・H200)の数値の再現ではない。",
            "corpus": info, "hparams": any_run["hparams"], "model_base": FULL_MODEL, "device": any_run["device"],
            "torch": any_run["torch"], "runs": slim, "main": MAIN, "bench": b, "analyze": an,
            "total_train_minutes": sum(v["train_seconds"] for v in runs.values() if not v.get("tag")) / 60,
            # 速度の測り直し(別プロセス)。あれば載せる。GPU の B=1 のデコードは CPU 側の起動待ちに左右され、ばらつきが大きい
            "speed_recheck": (json.loads((workdir / "recheck.json").read_text(encoding="utf-8"))
                              if (workdir / "recheck.json").exists() else None),
            # 2 回目の実験(tag="4k"): 4 モデル × 複数シード × 4,000 ステップ、"enc" の生成・速度・KV
            "second": second_experiment(workdir, runs, SECOND_TAG)}


SECOND_TAG = "4k"


def second_experiment(workdir: Path, runs: dict, tag: str) -> dict | None:
    seeds = seed_summary(runs, tag)
    if not seeds:
        return None
    gq = workdir / f"genquality_{tag}.json"
    return {"tag": tag, "seeds": seeds, "genbench": genbench_summary(workdir, tag),
            "genquality": json.loads(gq.read_text(encoding="utf-8")) if gq.exists() else None,
            "train_minutes_total": sum(r["train_seconds"] for r in runs.values() if r.get("tag") == tag) / 60}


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
        lo = min(x["val_bpb"] for r in runs.values() if not r.get("tag") for x in r["curve"])   # 1 回目の実験だけ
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


# 2 回目の実験の図。色はモデル(族)、線の種類は生成手順
SEC_COLORS = {"vanilla": "#257de0", "block": "#f47230", "photon": "#00b894", "photon_enc": "#c2307f"}
SEC_STYLE = {None: "-", "hier": "--", "rec": "-", "rec_win": ":"}
SEC_LABELS = {
    "ja": {"vanilla": "通常の Transformer", "block": "Block Transformer(簡略版)", "photon": "PHOTON 既定",
           "photon_enc": "PHOTON G(2) 入力 = X(1)"},
    "en": {"vanilla": "Vanilla Transformer", "block": "Block Transformer (simplified)", "photon": "PHOTON default",
           "photon_enc": "PHOTON G(2) input = X(1)"},
}


def _sec_label(lang, variant):
    for key in ("photon_enc", "photon", "vanilla", "block"):
        if variant == key or variant.startswith(key + "_"):
            mode = variant[len(key) + 1:] or None
            name = {"hier": "HierGen", "rec": "RecGen", "rec_win": "rec_win"}.get(mode, "")
            return key, mode, (SEC_LABELS[lang][key] + (f" {name}" if name else ""))
    raise KeyError(variant)


def plot_second(R: dict, out_img: Path) -> list[Path]:
    sec = R.get("second")
    if not sec:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs, written = R["runs"], []
    T = {"ja": {"c_t": "検証損失(平均、帯 = シード間の最小〜最大)", "s_t": "テスト損失(シードごと、横線 = 平均)",
                "step": "学習ステップ", "bpb": "検証損失(bits / バイト)", "tb": "テスト損失(bits / バイト)",
                "kv_t": "生成後の KV キャッシュ(B = 1、bf16、線 = 式、点 = 実測)", "ctx": "文脈長(トークン)",
                "kvb": "KV(バイト)", "tp_t": "デコード速度(B = {b}、{n} プロセスの平均、ひげ = 範囲)",
                "tps": "トークン / 秒", "prompt": "プロンプト長"},
         "en": {"c_t": "Validation loss (mean, band = min–max over seeds)", "s_t": "Test loss (per seed, bar = mean)",
                "step": "training step", "bpb": "validation loss (bits / byte)", "tb": "test loss (bits / byte)",
                "kv_t": "KV cache after generation (B = 1, bf16, lines = formula, dots = measured)",
                "ctx": "context length (tokens)", "kvb": "KV (bytes)",
                "tp_t": "Decode throughput (B = {b}, mean of {n} processes, whiskers = range)",
                "tps": "tokens / s", "prompt": "prompt length"}}
    for lang in ("ja", "en"):
        t = T[lang]
        d = out_img if lang == "ja" else out_img / "en"
        d.mkdir(parents=True, exist_ok=True)
        # 1. 複数シード
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
        for i, (key, info) in enumerate(sec["seeds"].items()):
            kind, dec2 = MODEL_KEYS[key]
            curves = [runs[run_name(kind, s, dec2=dec2, tag=sec["tag"])]["curve"] for s in info["seeds"]]
            steps = [c["step"] for c in curves[0]]
            ys = np.array([[c["val_bpb"] for c in cv] for cv in curves])
            col = SEC_COLORS[key]
            axes[0].plot(steps, ys.mean(0), color=col, label=f"{SEC_LABELS[lang][key]} (n={info['n']})")
            axes[0].fill_between(steps, ys.min(0), ys.max(0), color=col, alpha=0.18, linewidth=0)
            v = info["test"]["values"]
            axes[1].scatter([i] * len(v), v, color=col, s=64, zorder=3, edgecolor="white", linewidth=2)
            axes[1].hlines(info["test"]["mean"], i - 0.25, i + 0.25, color=col, linewidth=2)
        lo = min(x["test"]["min"] for x in sec["seeds"].values())
        axes[0].set_ylim(lo - 0.1, lo + 2.2)
        axes[0].set_xlabel(t["step"]); axes[0].set_ylabel(t["bpb"]); axes[0].set_title(t["c_t"])
        axes[0].legend(frameon=False)
        keys = list(sec["seeds"])
        axes[1].set_xticks(range(len(keys)), [SEC_LABELS[lang][k].replace(" ", "\n", 1) for k in keys], fontsize=8)
        axes[1].set_ylabel(t["tb"]); axes[1].set_title(t["s_t"]); axes[1].grid(axis="x", visible=False)
        fig.tight_layout()
        p = d / "photon_gpu_seeds.png"; fig.savefig(p, dpi=130); plt.close(fig); written.append(p)
        # 2. "enc" の生成: KV と速度
        gb = sec.get("genbench")
        if not gb:
            continue
        rows = gb["rows"]
        bs = sorted({r["batch"] for r in rows})
        fig, axes = plt.subplots(1, 1 + len(bs), figsize=(5 * (1 + len(bs)), 4.4), squeeze=False)
        ax = axes[0][0]
        for v, ys in gb["kv_curve"].items():
            key, mode, lab = _sec_label(lang, v)
            ax.plot(gb["kv_T"], [y * 2 for y in ys], color=SEC_COLORS[key], linestyle=SEC_STYLE[mode], label=lab)
            pts = [r for r in rows if r["variant"] == v and r["batch"] == 1 and r.get("measured_global_kv") is not None]
            ax.scatter([r["prompt_len"] + r["n_new"] for r in pts],
                       [(r["measured_global_kv"] + r["measured_local_kv_peak"]) * 2 for r in pts],
                       color=SEC_COLORS[key], s=56, zorder=3, edgecolor="white", linewidth=2)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel(t["ctx"]); ax.set_ylabel(t["kvb"]); ax.set_title(t["kv_t"], fontsize=9)
        for ax, bb in zip(axes[0][1:], bs):
            for v in gb["kv_curve"]:
                key, mode, lab = _sec_label(lang, v)
                pts = sorted([r for r in rows if r["variant"] == v and r["batch"] == bb and r.get("tps_mean")],
                             key=lambda r: r["prompt_len"])
                if not pts:
                    continue
                y = [r["tps_mean"] for r in pts]
                err = [[r["tps_mean"] - r["tps_min"] for r in pts], [r["tps_max"] - r["tps_mean"] for r in pts]]
                ax.errorbar([r["prompt_len"] for r in pts], y, yerr=err, color=SEC_COLORS[key],
                            linestyle=SEC_STYLE[mode], marker="o", markersize=6, capsize=3, label=lab)
            ax.set_xscale("log", base=2); ax.set_xlabel(t["prompt"]); ax.set_ylabel(t["tps"]); ax.set_ylim(bottom=0)
            ax.set_title(t["tp_t"].format(b=bb, n=gb["n_procs"]), fontsize=9)
        h, lab = axes[0][0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        p = d / "photon_gpu_enc_decode.png"; fig.savefig(p, dpi=130); plt.close(fig); written.append(p)
    return written


def report(workdir: Path, out: Path | None, quick: bool) -> dict:
    R = aggregate(workdir)
    json_dir = (out / "data") if out else ROOT / "docs" / "data"
    img_dir = (out / "img") if out else ROOT / "docs" / "img"
    json_dir.mkdir(parents=True, exist_ok=True)
    (json_dir / "photon_gpu_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for p in plot_all(R, img_dir) + plot_second(R, img_dir):
        print("[report] wrote", p)
    return R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "probe", "train", "bench", "analyze", "report", "genbench",
                                    "genquality"])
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
    ap.add_argument("--proc", type=int, default=0, help="genbench: 何回目のプロセスか(測る順番をずらす)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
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
    if a.cmd == "genbench":
        return genbench(a.workdir, a.quick, a.device, a.tag, a.proc, a.seed)
    if a.cmd == "genquality":
        return genquality(a.workdir, a.quick, a.device, a.tag, a.seeds)
    return report(a.workdir, a.out, a.quick)


if __name__ == "__main__":
    main()
