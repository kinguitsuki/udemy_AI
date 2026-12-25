"""学習・実装の様子を図にする。出力: docs/img/*.png(CPU で数十秒)

1. loss_overfit.png    … 小さな GPT が 1 本の系列を丸暗記できるか(学習の配線の確認)
2. attention_causal.png … 因果マスク付き Attention の重み(未来には注意しない)
3. rope_relative.png    … RoPE の内積が「位置の差」だけで決まること
4. lora_params.png      … LoRA のランク r と、学習するパラメータ数
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from models.gpt import GPT  # noqa: E402
from papers.lora import LoRALinear  # noqa: E402
from papers.rope import apply_rope  # noqa: E402
from transformer.attention import ScaledDotProductAttention  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)


def fig_loss():
    torch.manual_seed(0)
    model = GPT(vocab_size=20, d_model=32, num_heads=4, num_layers=2, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    seq = torch.tensor([[1, 5, 3, 7, 2, 9, 4, 8]])
    losses = []
    for _ in range(150):
        logits = model(seq[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 20), seq[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    plt.figure(figsize=(6, 3.6))
    plt.plot(losses)
    plt.axhline(torch.log(torch.tensor(20.0)).item(), ls="--", c="gray", label="当てずっぽう (ln 20)")
    plt.yscale("log"); plt.xlabel("ステップ"); plt.ylabel("損失(対数軸)")
    plt.title("小さな GPT が 1 本の系列を丸暗記する"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "loss_overfit.png", dpi=130); plt.close()
    print("loss first/last:", round(losses[0], 3), round(losses[-1], 4))


def fig_attention():
    torch.manual_seed(1)
    attn = ScaledDotProductAttention(dropout=0.0)
    q = k = v = torch.randn(1, 1, 8, 16)
    causal = torch.tril(torch.ones(8, 8)).view(1, 1, 8, 8)
    _, w_c = attn(q, k, v, causal)
    _, w_f = attn(q, k, v, None)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, w, t in zip(ax, (w_f, w_c), ("マスクなし(BERT 型: 双方向)", "因果マスク(GPT 型: 未来は見ない)")):
        im = a.imshow(w[0, 0].detach(), cmap="Blues", vmin=0, vmax=1)
        a.set_title(t, fontsize=10); a.set_xlabel("見られる位置(key)"); a.set_ylabel("見る位置(query)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="注意の重み"); plt.savefig(OUT / "attention_causal.png", dpi=130); plt.close()


def fig_rope():
    torch.manual_seed(0)
    q, k = torch.randn(32), torch.randn(32)
    L = 40
    m = torch.zeros(L, L)
    for i in range(L):
        for j in range(L):
            qi = apply_rope(q.view(1, 32), positions=torch.tensor([i]))
            kj = apply_rope(k.view(1, 32), positions=torch.tensor([j]))
            m[i, j] = (qi * kj).sum()
    plt.figure(figsize=(5.2, 4.4))
    plt.imshow(m, cmap="coolwarm"); plt.colorbar(label="Q·K の内積")
    plt.xlabel("key の位置 n"); plt.ylabel("query の位置 m")
    plt.title("RoPE: 斜めの縞 = 値は m−n だけで決まる"); plt.tight_layout()
    plt.savefig(OUT / "rope_relative.png", dpi=130); plt.close()


def fig_lora():
    d_in = d_out = 768
    rs = [1, 2, 4, 8, 16, 32, 64]
    params = [LoRALinear(torch.nn.Linear(d_in, d_out), r=r).trainable_parameters() for r in rs]
    full = d_in * d_out
    plt.figure(figsize=(6, 3.6))
    plt.bar([str(r) for r in rs], params, color="#1e88e5")
    plt.axhline(full, ls="--", c="gray", label=f"全部学習 = {full:,} 個")
    plt.yscale("log"); plt.xlabel("ランク r"); plt.ylabel("学習するパラメータ数(対数軸)")
    plt.title("LoRA: 768×768 の線形層"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT / "lora_params.png", dpi=130); plt.close()
    print("lora params:", dict(zip(rs, params)))


if __name__ == "__main__":
    fig_loss(); fig_attention(); fig_rope(); fig_lora()
