r"""
examples/step_by_step_demo.py
─────────────────────────────
Transformer の内部処理を 1 ステップずつ実行し、
テンソルの形状・値・意図を逐一出力するデモスクリプト。

【使い方】
    cd c:\project\practice\udemy_AI
    python examples/step_by_step_demo.py

【このスクリプトで学べること】
    - テキスト → 数字 → ベクトル への変換フロー
    - Attention 計算の具体的なステップ（小さな数値例）
    - テンソルの形状が各ステップでどう変わるか
    - GPT / BERT / Seq2Seq それぞれの forward pass の違い
    - 自己回帰生成ループの仕組み
"""

import os
import sys
import math

# ── プロジェクトルートを sys.path に追加（他モジュールをインポートできるようにする）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 出力をファイルへ流すと、Windows では cp932 になり「—」などで落ちる。書けない文字は ? にして続ける
sys.stdout.reconfigure(errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# ユーティリティ: 見やすい出力ヘルパー
# ─────────────────────────────────────────────

def section(title: str):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)

def step(label: str):
    print(f"\n── {label} ──")

def show_tensor(name: str, t: torch.Tensor, show_values: bool = True, max_elems: int = 6):
    """テンソルの名前・形状・一部の値を表示する"""
    print(f"  {name}")
    print(f"    形状 (shape): {list(t.shape)}")
    if show_values and t.numel() > 0:
        flat = t.detach().float().flatten()[:max_elems].tolist()
        vals = ", ".join(f"{v:.4f}" for v in flat)
        if t.numel() > max_elems:
            vals += ", ..."
        print(f"    値 (先頭{min(max_elems, t.numel())}要素): [{vals}]")


# ─────────────────────────────────────────────
# セクション 1: テキストの前処理（トークン化）
# ─────────────────────────────────────────────

section("セクション 1: テキストの前処理（トークン化）")

print("""
【目的】
  コンピュータは文字列をそのまま扱えないため、
  まず各単語に「整数 ID」を割り当てる。
  これが「トークナイズ」（tokenize）と呼ばれる処理。
""")

from data.tokenizer import SimpleTokenizer

tokenizer = SimpleTokenizer()
texts = ["the quick brown fox", "machine learning is fun"]
tokenizer.build_vocab(texts)

step("1.1  語彙の構築（build_vocab）")
print(f"  入力テキスト: {texts}")
print(f"  語彙サイズ: {tokenizer.vocab_size}  ← 特殊トークン7個 + 一般単語")
print(f"  token2id (先頭10件): { {k:v for k,v in list(tokenizer.token2id.items())[:10]} }")
print()
print("  【特殊トークン一覧】")
for tok, idx in tokenizer.SPECIAL_TOKENS.items():
    print(f"    {tok:8s} = ID {idx}")

step("1.2  エンコード（encode）")
text = "the quick brown fox"
ids_plain    = tokenizer.encode(text)
ids_with_bos = tokenizer.encode(text, add_bos=True, add_eos=True)

print(f"  入力テキスト: '{text}'")
print(f"  encode() → {ids_plain}")
print(f"  encode(add_bos=True, add_eos=True) → {ids_with_bos}")
print(f"    ↑ 先頭に BOS(ID=1)、末尾に EOS(ID=2) が付いた")

step("1.3  パディング（pad）— バッチ処理のために長さを揃える")
ids = ids_with_bos
padded, attn_mask = tokenizer.pad(ids, max_length=10)
print(f"  元の長さ: {len(ids)}  →  パディング後の長さ: {len(padded)}")
print(f"  padded_ids:    {padded}")
print(f"  attention_mask:{attn_mask}")
print(f"    ↑ PAD(0) の位置は 0、有効トークンは 1")
print()
print("  【attention_mask の目的】")
print("  PAD は意味のないダミーなので、モデルが参照しないようフラグを立てる。")
print("  Encoder の Self-Attention で PAD 位置の Attention スコアを -inf にする。")


# ─────────────────────────────────────────────
# セクション 2: Embedding — 整数 ID → 連続ベクトル
# ─────────────────────────────────────────────

section("セクション 2: Embedding（単語 ID → ベクトル）")

print("""
【目的】
  整数 ID のままでは「意味の近さ」を計算できない。
  各 ID を「d_model 次元の連続ベクトル」に変換することで、
  ベクトルの内積やコサイン類似度で意味の近さを表現できる。

  nn.Embedding の内部:
    vocab_size × d_model の重み行列（lookup table）
    → ID をインデックスとして対応する行を取り出すだけ
""")

d_model = 16  # デモ用に小さい値
embedding = nn.Embedding(num_embeddings=tokenizer.vocab_size, embedding_dim=d_model)

step("2.1  単一テキストの埋め込み")
ids_tensor = torch.tensor([ids_with_bos])           # (1, seq_len)
emb_out    = embedding(ids_tensor)                  # (1, seq_len, d_model)

print(f"  入力 token IDs: {ids_tensor[0].tolist()}")
show_tensor("  入力 ids_tensor", ids_tensor)
show_tensor("  埋め込み後 emb_out", emb_out)
print(f"  ← 各トークン ID が {d_model} 次元のベクトルに変換された")

step("2.2  埋め込みのスケーリング（× √d_model）")
scale  = math.sqrt(d_model)
emb_scaled = emb_out * scale

print(f"  √d_model = √{d_model} ≈ {scale:.3f}")
show_tensor("  スケール前", emb_out)
show_tensor("  スケール後", emb_scaled)
print()
print("  【なぜスケーリングするか】")
print(f"  原論文 Section 3.4 に合わせて √{d_model} 倍する。")
print(f"  nn.Embedding の既定の初期値は N(0, 1) なので、掛けると標準偏差は約 {scale:.1f}。")
print("  Positional Encoding（RMS 約 0.71）より大きい。両者の大きさが揃うわけではない。")

step("2.3  バッチ処理（複数テキストを同時に処理）")
texts_batch = [
    tokenizer.encode("the quick brown fox", add_bos=True, add_eos=True),
    tokenizer.encode("machine learning",    add_bos=True, add_eos=True),
]
max_len = max(len(ids) for ids in texts_batch)
padded_batch = []
for ids in texts_batch:
    padded, _ = tokenizer.pad(ids, max_len)
    padded_batch.append(padded)

batch_tensor = torch.tensor(padded_batch)                  # (2, max_len)
batch_emb    = embedding(batch_tensor)                     # (2, max_len, d_model)
show_tensor("  バッチ入力 batch_tensor",  batch_tensor, show_values=False)
show_tensor("  バッチ埋め込み batch_emb", batch_emb,    show_values=False)
print(f"  ← (batch={batch_tensor.shape[0]}, seq_len={batch_tensor.shape[1]}, d_model={d_model})")


# ─────────────────────────────────────────────
# セクション 3: Positional Encoding — 位置情報の注入
# ─────────────────────────────────────────────

section("セクション 3: Positional Encoding（位置情報の付加）")

print("""
【問題】
  Transformer は全トークンを並列処理するため、
  「どのトークンが何番目か」という情報が自然には存在しない。
  RNN と違い、順番を処理に組み込む仕組みがないため、
  "the cat sat" と "sat cat the" を区別できない。

【解決策】
  各位置に固有のベクトル（Positional Encoding, PE）を加算する。
  PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
  PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )
""")

from transformer.positional_encoding import PositionalEncoding

pe_module = PositionalEncoding(d_model=d_model, max_len=50)

step("3.1  PE テーブルの中身を確認")
# register_buffer 'pe' に (1, max_len, d_model) のテーブルが入っている
pe_table = pe_module.pe[0]  # (max_len, d_model)
print(f"  PE テーブル形状: {list(pe_table.shape)}  ← (max_len=50, d_model={d_model})")
print()
print("  位置ごとの PE 値（最初の 4 位置、最初の 8 次元）:")
for pos in range(4):
    vals = pe_table[pos, :8].tolist()
    vals_str = " ".join(f"{v:7.4f}" for v in vals)
    print(f"    pos={pos}: [{vals_str} ...]")
print()
print("  ← sin/cos が混在している。次元が進むほど波長が長くなる。")

step("3.2  埋め込みに PE を加算")
x = emb_scaled  # (1, seq_len, d_model)
x_pe = pe_module(x)
show_tensor("  PE 加算前 x",    x)
show_tensor("  PE 加算後 x_pe", x_pe)
print(f"  ← 値が少し変わった（位置情報が加わった）")


# ─────────────────────────────────────────────
# セクション 4: Scaled Dot-Product Attention（数値で追う）
# ─────────────────────────────────────────────

section("セクション 4: Scaled Dot-Product Attention（小さな数値例）")

print("""
【概念】
  Attention(Q, K, V) = softmax( Q × K^T / √d_k ) × V

  Q (Query)  = 「何を探しているか」
  K (Key)    = 「何について書かれているか」
  V (Value)  = 「実際の内容」

  → Q と K の内積で「類似度スコア」を計算し、
    softmax で「注目確率」に変換して、V を重み付け平均する。

  例え: 図書館で本を探す
    Q = 「機械学習の本を探しています」（検索クエリ）
    K = 各本の「タイトル・ジャンル」（索引）
    V = 各本の「実際の内容」
    → Q に近い K を持つ本の V を多く取り込む
""")

# seq_len=3, d_k=4 の小さなサンプル
seq_len = 3
d_k     = 4

# 手作りの Q, K, V（意味が分かりやすい値）
Q = torch.tensor([[[1.0, 0.0, 1.0, 0.0],   # 位置0: [1,0,1,0]
                   [0.0, 1.0, 0.0, 1.0],    # 位置1: [0,1,0,1]
                   [1.0, 1.0, 0.0, 0.0]]])  # 位置2: [1,1,0,0]
K = Q.clone()   # Self-Attention: Q = K = V = 同じ入力
V = torch.tensor([[[1.0, 0.0, 0.0, 0.0],   # 位置0の Value
                   [0.0, 1.0, 0.0, 0.0],    # 位置1の Value
                   [0.0, 0.0, 1.0, 0.0]]])  # 位置2の Value

step("4.1  入力の確認")
print(f"  Q, K の形状: {list(Q.shape)}  ← (batch=1, seq={seq_len}, d_k={d_k})")
print(f"  V の形状:    {list(V.shape)}")
print(f"\n  Q の値（各行が各位置の Query ベクトル）:")
for i, row in enumerate(Q[0]):
    print(f"    Q[{i}] = {row.tolist()}")

step("4.2  Step1: スコア計算 = Q × K^T")
scores = torch.matmul(Q, K.transpose(-2, -1))
print(f"  Q の形状:   {list(Q.shape)}")
print(f"  K^T の形状: {list(K.transpose(-2,-1).shape)}")
print(f"  scores 形状: {list(scores.shape)}  ← (batch, seq_q={seq_len}, seq_k={seq_len})")
print(f"\n  scores（= 各位置の Q が各位置の K にどれだけ近いか）:")
for i in range(seq_len):
    print(f"    位置{i}の Q → 各 K との内積: {scores[0, i].tolist()}")
print(f"\n  ← 対角成分が大きい（自分の K に最も近い）のは自然")

step("4.3  Step2: √d_k でスケール")
scores_scaled = scores / math.sqrt(d_k)
print(f"  d_k = {d_k}, √d_k = {math.sqrt(d_k):.4f}")
print(f"  スケール前 scores の最大値: {scores.max().item():.4f}")
print(f"  スケール後 scores の最大値: {scores_scaled.max().item():.4f}")
print()
print("  【なぜ √d_k で割るのか】")
print(f"  d_k={d_k} 次元のベクトルの内積は、次元が大きくなると値が大きくなる。")
print(f"  値が大きすぎると softmax が飽和して勾配が消える。")
print(f"  √d_k で割って分散を 1 に正規化することで安定した学習ができる。")

step("4.4  Step3: Causal Mask（未来を遮断）")
causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
print(f"  Causal Mask（下三角 True, 上三角 False）:")
for i, row in enumerate(causal_mask):
    print(f"    行{i}: {row.tolist()}")
print(f"  ← 位置0は自分(0)だけ見える、位置1は(0,1)が見える、...")
print()
scores_masked = scores_scaled.masked_fill(~causal_mask.unsqueeze(0), float('-inf'))
print(f"  マスク適用後 scores:")
for i in range(seq_len):
    print(f"    位置{i}: {scores_masked[0, i].tolist()}")
print(f"  ← -inf の位置は softmax 後に確率 ≈ 0 になる")

step("4.5  Step4: Softmax → 注目確率（Attention Weights）")
attn_weights = F.softmax(scores_masked, dim=-1)
print(f"  Attention Weights（各行の合計 = 1.0）:")
for i in range(seq_len):
    row = attn_weights[0, i].tolist()
    total = sum(row)
    print(f"    位置{i}: {[f'{v:.4f}' for v in row]}  合計={total:.4f}")
print()
print(f"  ← 位置0は自分(位置0)に 100% 注目（他は -inf だったため）")
print(f"  ← 位置2は位置0, 1, 2 に分散して注目")

step("4.6  Step5: V の重み付き和 = コンテキストベクトル")
output = torch.matmul(attn_weights, V)
print(f"  attn_weights 形状: {list(attn_weights.shape)}")
print(f"  V 形状:            {list(V.shape)}")
print(f"  output 形状:       {list(output.shape)}  ← 入力と同じ (1, {seq_len}, {d_k})")
print()
print(f"  output（各位置のコンテキストベクトル）:")
for i in range(seq_len):
    print(f"    位置{i}: {output[0, i].tolist()}")
print()
print(f"  ← V[0]=[1,0,0,0], V[1]=[0,1,0,0], V[2]=[0,0,1,0] の重み付き平均")
print(f"    位置0 → [1,0,0,0] に近い（自分だけ参照）")
print(f"    位置2 → 3つの V を混ぜた値（過去全てを参照）")


# ─────────────────────────────────────────────
# セクション 5: Multi-Head Attention（形状変化を追う）
# ─────────────────────────────────────────────

section("セクション 5: Multi-Head Attention（形状変化を追う）")

print("""
【なぜ複数のヘッド?】
  1つの Attention では 1 つの「注目パターン」しか学べない。
  ヘッドを4つに分けると：
    ヘッド1: 文法的な依存関係を学習（主語-動詞）
    ヘッド2: 意味的な関係を学習（"bank" - "money" or "river"）
    ヘッド3: 位置的な近さを学習
    ヘッド4: 照応関係を学習（"it" が何を指すか）
  → 複数の観点を並列に学習できる
""")

from transformer.attention import MultiHeadAttention

d_model_mha = 64
num_heads   = 4
d_k_mha     = d_model_mha // num_heads   # = 16

mha = MultiHeadAttention(d_model=d_model_mha, num_heads=num_heads)

# 入力
batch_size = 2
seq_len_mha = 5
x = torch.randn(batch_size, seq_len_mha, d_model_mha)

step("5.1  入力と線形射影")
show_tensor("  入力 x", x, show_values=False)
print(f"  ← (batch={batch_size}, seq={seq_len_mha}, d_model={d_model_mha})")

with torch.no_grad():
    Q_proj = mha.W_q(x)
    K_proj = mha.W_k(x)
    V_proj = mha.W_v(x)

show_tensor("  W_q 射影後 Q_proj", Q_proj, show_values=False)
print(f"  ← 形状は変わらない (batch, seq, d_model) だが、学習された変換が適用された")

step("5.2  ヘッド分割（split_heads）")
with torch.no_grad():
    Q_split = mha.split_heads(Q_proj)
show_tensor("  split_heads 後 Q_split", Q_split, show_values=False)
print(f"  ← (batch={batch_size}, num_heads={num_heads}, seq={seq_len_mha}, d_k={d_k_mha})")
print(f"  変換: (batch, seq, d_model) → (batch, num_heads, seq, d_k)")
print(f"        ({batch_size}, {seq_len_mha}, {d_model_mha}) → ({batch_size}, {num_heads}, {seq_len_mha}, {d_k_mha})")
print(f"  d_k = d_model / num_heads = {d_model_mha} / {num_heads} = {d_k_mha}")

step("5.3  Attention 計算 + ヘッド結合")
with torch.no_grad():
    output, weights = mha(x, x, x)  # Self-Attention

show_tensor("  出力 output",  output,  show_values=False)
show_tensor("  Attention weights", weights, show_values=False)
print(f"  ← output: (batch={batch_size}, seq={seq_len_mha}, d_model={d_model_mha})")
print(f"  ← weights: (batch={batch_size}, num_heads={num_heads}, seq_q={seq_len_mha}, seq_k={seq_len_mha})")
print()
print(f"  【ヘッド結合の流れ】")
print(f"  (batch, num_heads, seq, d_k)  → transpose → (batch, seq, num_heads, d_k)")
print(f"  → contiguous → view → (batch, seq, d_model)")
print(f"  → W_o 線形射影 → (batch, seq, d_model)")


# ─────────────────────────────────────────────
# セクション 6: Encoder Layer（全処理フロー）
# ─────────────────────────────────────────────

section("セクション 6: Encoder Layer（1ブロックの全処理フロー）")

print("""
【Encoder Layer の処理フロー（Post-norm）】
  入力 x
    ↓ (1) Self-Attention（全トークンが互いを参照）
    ↓ (2) 残差接続: x = x + attn_output
    ↓ (3) Layer Normalization
    ↓ (4) FFN（位置ごとの非線形変換）
    ↓ (5) 残差接続: x = x + ffn_output
    ↓ (6) Layer Normalization
  出力 x  （形状は変わらない）
""")

from transformer.encoder import EncoderLayer

layer = EncoderLayer(d_model=64, num_heads=4, d_ff=256)
x = torch.randn(2, 5, 64)

step("6.1  各サブレイヤを手動で追う")
show_tensor("  ① 入力 x", x, show_values=False)

with torch.no_grad():
    # Self-Attention
    attn_out, _ = layer.self_attn(x, x, x)
show_tensor("  ② Self-Attention 出力", attn_out, show_values=False)

    # 残差接続 + LayerNorm
x_after_norm1 = layer.norm1(x + attn_out)
show_tensor("  ③ 残差 + LayerNorm1", x_after_norm1, show_values=False)
print(f"    ← x = x + attn_out  でショートカット経路を通る")
print(f"    ← LayerNorm で平均=0, 標準偏差=1 に正規化（学習可能な γ,β を適用）")

with torch.no_grad():
    # FFN
    ffn_out = layer.ffn(x_after_norm1)
show_tensor("  ④ FFN 出力", ffn_out, show_values=False)
print(f"    ← Linear({64}→{256}) → GELU → Linear({256}→{64})")
print(f"    ← d_ff = {64}×4 = {256}（標準は d_model の 4 倍）")

x_final = layer.norm2(x_after_norm1 + ffn_out)
show_tensor("  ⑤ 残差 + LayerNorm2 （最終出力）", x_final, show_values=False)

step("6.2  layer() で一括処理した場合と形状が一致することを確認")
with torch.no_grad():
    x_oneliner = layer(torch.randn(2, 5, 64))
show_tensor("  layer(x) の出力", x_oneliner, show_values=False)
print(f"  ← 入力と同じ (2, 5, 64)  ← Encoder は形状を変えない")


# ─────────────────────────────────────────────
# セクション 7: GPT の forward pass
# ─────────────────────────────────────────────

section("セクション 7: GPT の forward pass（テキスト生成モデル）")

print("""
【GPT の特徴】
  - Decoder-only（デコーダのみ）の Transformer
  - 各位置で「左側のトークンだけ」を参照（因果マスク）
  - 「次のトークン」を予測する言語モデル
  - Pre-norm スタイル（LayerNorm をサブレイヤの前に適用）

【forward の流れ】
  input_ids (batch, seq_len)
    ↓ Embedding + スケーリング
    ↓ Positional Encoding
    ↓ GPTLayer × num_layers  （各層で Self-Attn + FFN）
    ↓ 最終 LayerNorm
    ↓ output_head (Linear: d_model → vocab_size)
  logits (batch, seq_len, vocab_size)
""")

from models.gpt import GPT

gpt = GPT(vocab_size=tokenizer.vocab_size, d_model=64, num_heads=4, num_layers=2, d_ff=256)
# ID は tokenizer.encode で作る（手で書いた ID は、語彙サイズを超えると IndexError になる）
input_ids = torch.tensor([tokenizer.encode("the quick brown fox", add_bos=True)])  # (batch=1, seq=5)

step("7.1  入力 → Embedding")
show_tensor("  input_ids", input_ids)
with torch.no_grad():
    emb = gpt.token_embedding(input_ids) * math.sqrt(gpt.d_model)
show_tensor("  Embedding + scale", emb, show_values=False)
print(f"  ← (1, 5) → ({1}, 5, {64})")

step("7.2  因果マスクの生成")
seq_len_gpt = input_ids.size(1)
causal_mask_gpt = torch.tril(torch.ones(seq_len_gpt, seq_len_gpt)).unsqueeze(0)
print(f"  Causal Mask 形状: {list(causal_mask_gpt.shape)}")
print(f"  Causal Mask:\n{causal_mask_gpt[0]}")
print(f"  ← 0（False）の位置への Attention を禁止 → 未来は見えない")

step("7.3  全体の forward pass")
with torch.no_grad():
    logits = gpt(input_ids)
show_tensor("  logits", logits, show_values=False)
print(f"  ← (batch=1, seq=5, vocab={tokenizer.vocab_size})")
print(f"  ← 各位置で「次のトークン」の未正規化スコア（logit）")

step("7.4  次トークンのサンプリング（位置 4 から）")
next_logit = logits[0, -1, :]                        # (vocab_size,)
probs      = F.softmax(next_logit, dim=-1)            # 確率に変換
top5_probs, top5_ids = torch.topk(probs, 5)
print(f"  最後の位置 (位置4) の確率上位 5 トークン:")
for rank, (tid, prob) in enumerate(zip(top5_ids, top5_probs), 1):
    tok = tokenizer.id2token.get(tid.item(), f"ID={tid.item()}")
    print(f"    {rank}位: '{tok}' (ID={tid.item()}, 確率={prob.item():.4f})")

step("7.5  Weight Tying の確認")
print(f"  token_embedding.weight 形状: {list(gpt.token_embedding.weight.shape)}")
print(f"  output_head.weight 形状:     {list(gpt.output_head.weight.shape)}")
same = gpt.token_embedding.weight.data_ptr() == gpt.output_head.weight.data_ptr()
print(f"  同じメモリを参照しているか: {same}  ← Weight Tying 有効")
print(f"  ← パラメータ節約: {tokenizer.vocab_size} × {64} = {tokenizer.vocab_size * 64:,} 個")


# ─────────────────────────────────────────────
# セクション 8: BERT の forward pass
# ─────────────────────────────────────────────

section("セクション 8: BERT の forward pass（感情分析モデル）")

print("""
【BERT の特徴】
  - Encoder-only（エンコーダのみ）の Transformer
  - 全トークンが左右両方を参照できる（双方向 Attention）
  - 先頭に [CLS] トークンを付加して分類に使用
  - GPT と異なり因果マスクは使わない（PAD マスクのみ）

【forward の流れ】
  [CLS, t1, t2, ..., PAD, PAD] (batch, seq_len)
    ↓ Encoder（双方向 Self-Attention × N 層）
    ↓ encoder_output[:, 0, :] で [CLS] 表現だけ取り出す
    ↓ 分類ヘッド（Linear → Tanh → Dropout → Linear）
  logits (batch, num_classes=3)
""")

from models.bert import BERTClassifier

bert = BERTClassifier(vocab_size=tokenizer.vocab_size, num_classes=3,
                      d_model=64, num_heads=4, num_layers=2, d_ff=256)

# [CLS]=4 を先頭に付けてエンコード
text = "this movie was wonderful"
ids  = tokenizer.encode(text, add_cls=True)
padded, mask = tokenizer.pad(ids, max_length=10)

input_ids_bert = torch.tensor([padded])
attn_mask_bert = torch.tensor([mask])

step("8.1  入力の確認")
print(f"  テキスト: '{text}'")
print(f"  encode(add_cls=True) → {ids}")
print(f"  padded:  {padded}")
print(f"  mask:    {mask}")
print(f"           ↑ [CLS]=4 が先頭、有効トークンは 1、PAD は 0")

step("8.2  Encoder 出力の形状")
with torch.no_grad():
    enc_out = bert.encoder(input_ids_bert,
                            attn_mask_bert.unsqueeze(1).unsqueeze(2))
show_tensor("  encoder 出力", enc_out, show_values=False)
print(f"  ← (batch=1, seq=10, d_model=64)")
print(f"  ← 各トークンが左右両方の文脈を加味した表現になっている")

step("8.3  [CLS] トークンを取り出す")
cls_vec = enc_out[:, 0, :]   # (batch, d_model)
show_tensor("  [CLS] ベクトル cls_vec", cls_vec)
print(f"  ← enc_out[:, 0, :] = 先頭インデックス(0)の表現")
print(f"  ← この 64 次元ベクトルが「文全体の意味」を集約している")

step("8.4  分類ヘッドの出力")
with torch.no_grad():
    logits = bert(input_ids_bert, attn_mask_bert)
probs  = F.softmax(logits, dim=-1)
labels = ['Negative', 'Positive', 'Neutral']
show_tensor("  logits", logits)
print(f"  各クラスの確率（softmax 後）:")
for label, prob in zip(labels, probs[0]):
    bar = "█" * int(prob.item() * 20)
    print(f"    {label:10s}: {prob.item():.4f}  {bar}")
print(f"  ← まだ学習前なのでほぼランダム（Positive とは限らない）")


# ─────────────────────────────────────────────
# セクション 9: Seq2Seq の forward pass（Teacher Forcing）
# ─────────────────────────────────────────────

section("セクション 9: Seq2Seq の forward pass（要約・Teacher Forcing）")

print("""
【Seq2Seq の特徴】
  - Encoder-Decoder 構成
  - Encoder: 原文全体を読んで memory（圧縮表現）を作る
  - Decoder: memory を参照しながら要約文を生成
  - 学習時: Teacher Forcing（正解トークンを入力として使う）
  - 推論時: Greedy Decoding（各ステップで argmax を選ぶ）

【Teacher Forcing のデータ配置】
  tgt_full   = [BOS, s1, s2, s3, EOS]
  tgt_input  = [BOS, s1, s2, s3]   ← Decoder 入力（最後を除く）
  tgt_target = [s1,  s2, s3, EOS]  ← 各位置の正解（最初を除く）

  位置0: BOS を入力 → s1 を予測
  位置1: s1 を入力  → s2 を予測
  位置2: s2 を入力  → s3 を予測
  位置3: s3 を入力  → EOS を予測
""")

from models.seq2seq import Seq2SeqSummarizer

summarizer = Seq2SeqSummarizer(
    vocab_size=tokenizer.vocab_size, d_model=64,
    num_heads=4, num_layers=2, d_ff=256
)

# サンプルデータ
src_ids, _ = tokenizer.pad(tokenizer.encode("machine learning is fun fox"), max_length=8)
tgt_full   = tokenizer.encode("machine learning fun", add_bos=True, add_eos=True)
src        = torch.tensor([src_ids])          # 原文（5 トークン + パディング 3 個）
tgt_input  = torch.tensor([tgt_full[:-1]])    # [BOS, s1, s2, s3]
tgt_target = torch.tensor([tgt_full[1:]])     # [s1, s2, s3, EOS]

step("9.1  入力の確認")
show_tensor("  src（原文）", src)
show_tensor("  tgt_input（Decoder 入力）", tgt_input)
show_tensor("  tgt_target（正解）", tgt_target)

step("9.2  Encoding: 原文 → memory")
from transformer.transformer import Transformer
src_mask = Transformer.make_padding_mask(src, pad_idx=0)
with torch.no_grad():
    memory = summarizer.transformer.encode(src, src_mask)
show_tensor("  memory（Encoder 出力）", memory, show_values=False)
print(f"  ← (batch=1, src_len=8, d_model=64)")
print(f"  ← 原文の各トークンが文脈を加味した表現に変換された")

step("9.3  Decoding（1 ステップずつ追う）")
tgt_len = tgt_input.size(1)
tgt_causal_mask = Transformer.make_causal_mask(tgt_len, src.device)
tgt_pad_mask    = Transformer.make_padding_mask(tgt_input, pad_idx=0)
tgt_mask        = tgt_causal_mask & tgt_pad_mask

with torch.no_grad():
    dec_out = summarizer.transformer.decode(tgt_input, memory, tgt_mask, src_mask)
show_tensor("  Decoder 出力", dec_out, show_values=False)
print(f"  ← (batch=1, tgt_len=4, d_model=64)")

step("9.4  出力ヘッドと損失計算")
with torch.no_grad():
    logits = summarizer.transformer.output_proj(dec_out)
show_tensor("  logits", logits, show_values=False)
print(f"  ← (batch=1, tgt_len=4, vocab={tokenizer.vocab_size})")

criterion = nn.CrossEntropyLoss(ignore_index=0)
loss = criterion(logits.view(-1, tokenizer.vocab_size), tgt_target.view(-1))
print(f"\n  CrossEntropyLoss = {loss.item():.4f}")
print(f"  計算: logits.view(-1, vocab) 形状 = {list(logits.view(-1, tokenizer.vocab_size).shape)}")
print(f"        tgt_target.view(-1) 形状  = {list(tgt_target.view(-1).shape)}")
print(f"  ← まだ学習前なのでランダム予測に近い損失（log(vocab_size) ≈ {math.log(tokenizer.vocab_size):.2f}）")


# ─────────────────────────────────────────────
# セクション 10: 自己回帰生成ループ
# ─────────────────────────────────────────────

section("セクション 10: 自己回帰生成ループの可視化")

print("""
【自己回帰生成とは?】
  「今まで生成したトークン列を入力にして、次のトークンを予測する」
  ことを繰り返すシーケンシャルな生成手法。

  t=0: [BOS] → 次トークンを予測 → "the" を生成
  t=1: [BOS, "the"] → 次トークンを予測 → "quick" を生成
  t=2: [BOS, "the", "quick"] → 次トークンを予測 → "brown" を生成
  ...
  EOS が出るか max_new_tokens に達したら終了

【GPT.generate() の内部】
  for step in range(max_new_tokens):
      logits = model(generated)        ← 全系列をフォワード
      next_logit = logits[:, -1, :]   ← 最後の位置だけ使う
      next_token = sample(next_logit) ← サンプリング
      generated = cat([generated, next_token])  ← 系列を伸ばす
""")

gpt.eval()
prompt_ids = torch.tensor([tokenizer.encode("the", add_bos=True)])  # [BOS, "the"]

step("10.1  各ステップの詳細ログ")
print(f"  プロンプト: {prompt_ids[0].tolist()} = [BOS, 'the']")
generated = prompt_ids.clone()

for t in range(4):
    with torch.no_grad():
        logits_gen = gpt(generated)               # (1, current_len, vocab)

    next_logit     = logits_gen[0, -1, :]         # (vocab,) 最後の位置
    probs_gen      = F.softmax(next_logit, dim=-1)
    next_token     = torch.multinomial(probs_gen, num_samples=1)
    next_tok_id    = next_token.item()
    next_tok_str   = tokenizer.id2token.get(next_tok_id, f"ID={next_tok_id}")
    next_tok_prob  = probs_gen[next_tok_id].item()

    print(f"\n  --- ステップ {t+1} ---")
    print(f"  入力系列:      {generated[0].tolist()}  (長さ={generated.size(1)})")
    print(f"  logits の形状: {list(logits_gen.shape)}")
    print(f"  使う位置:      最後 (位置{generated.size(1)-1})")
    print(f"  予測トークン:  '{next_tok_str}' (ID={next_tok_id}, 確率={next_tok_prob:.4f})")

    generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
    print(f"  更新後の系列: {generated[0].tolist()}")

print(f"\n  最終生成系列: {generated[0].tolist()}")
print(f"  デコード:     '{tokenizer.decode(generated[0].tolist())}'")

step("10.2  Seq2Seq の推論（Greedy Decoding）との違い")
print(f"""
  GPT の推論:
    Encoder なし。generated 系列だけをフォワードして次トークン予測。
    毎ステップ全系列を再計算（KV Cache を使えば効率化可能）。

  Seq2Seq の推論:
    Encoder を1回だけ実行 → memory（原文の表現）を作成
    各ステップで decode(generated_so_far, memory) を呼ぶ
    → Encoder の再計算なしでデコードを繰り返せる

  → Seq2Seq は Encoder を使い回せるので推論が効率的
""")


# ─────────────────────────────────────────────
# セクション 11: 損失計算と学習ステップ
# ─────────────────────────────────────────────

section("セクション 11: 損失計算と学習ステップ（1バッチ分）")

print("""
【学習の1ステップ】
  1. optimizer.zero_grad()  前バッチの勾配をリセット
  2. logits = model(input)  フォワードパス
  3. loss = criterion(logits, target)  損失計算
  4. loss.backward()        バックプロパゲーション（勾配計算）
  5. clip_grad_norm_(...)   勾配クリッピング
  6. optimizer.step()       パラメータ更新
""")

from torch.optim import AdamW

tiny_gpt = GPT(vocab_size=tokenizer.vocab_size, d_model=32, num_heads=4, num_layers=1, d_ff=128)
optimizer = AdamW(tiny_gpt.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=0)

# ダミーバッチ
batch_ids    = torch.tensor([tokenizer.encode(t, add_bos=True, add_eos=True)
                             for t in ("the quick fox", "machine learning fun")])  # (batch=2, 5)
batch_input  = batch_ids[:, :-1]  # (batch=2, seq=4)
batch_target = batch_ids[:, 1:]   # (batch=2, seq=4)

step("11.1  フォワードパスと損失計算")
optimizer.zero_grad()                              # ① 勾配リセット

logits_train = tiny_gpt(batch_input)               # ② フォワード
show_tensor("  logits", logits_train, show_values=False)
print(f"  ← (batch=2, seq=4, vocab={tokenizer.vocab_size})")

loss_before = criterion(
    logits_train.view(-1, tokenizer.vocab_size),   # (8, vocab)
    batch_target.reshape(-1)                        # (8,)
)
print(f"\n  loss（学習前）: {loss_before.item():.4f}")
print(f"  理論的な初期値: log(vocab_size) = log({tokenizer.vocab_size}) ≈ {math.log(tokenizer.vocab_size):.4f}")

step("11.2  バックプロパゲーションと勾配確認")
loss_before.backward()                             # ④ 逆伝播

# 一部パラメータの勾配を確認
for name, param in tiny_gpt.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        print(f"  {name:40s}: grad norm = {grad_norm:.6f}")
    break  # 最初の1つだけ表示

step("11.3  勾配クリッピング")
total_norm_before = torch.nn.utils.clip_grad_norm_(tiny_gpt.parameters(), max_norm=1.0)
print(f"  クリッピング前の勾配ノルム: {total_norm_before.item():.6f}")
print(f"  max_norm=1.0 で制限 → 大きすぎる勾配（勾配爆発）を防ぐ")

step("11.4  パラメータ更新と損失変化")
optimizer.step()                                    # ⑥ 更新

# 更新後の損失を確認
with torch.no_grad():
    logits_after = tiny_gpt(batch_input)
    loss_after   = criterion(
        logits_after.view(-1, tokenizer.vocab_size),
        batch_target.reshape(-1)
    )
print(f"  更新前 loss: {loss_before.item():.6f}")
print(f"  更新後 loss: {loss_after.item():.6f}")
direction = "↓ 減少" if loss_after.item() < loss_before.item() else "↑ 増加（このステップでは偶然増えることもある）"
print(f"  {direction}")
print(f"\n  ← これを何千・何万回繰り返すことで Loss が安定して下がっていく")


# ─────────────────────────────────────────────
# 最終サマリー
# ─────────────────────────────────────────────

section("まとめ: データフローのおさらい")

print("""
  テキスト
    ↓ SimpleTokenizer.encode()
  整数 ID リスト  [1, 42, 78, 95, 2]
    ↓ torch.tensor + DataLoader
  バッチテンソル  (batch, seq_len)
    ↓ nn.Embedding + √d_model スケーリング
  埋め込みテンソル (batch, seq_len, d_model)
    ↓ PositionalEncoding（加算）
  位置情報付きテンソル (batch, seq_len, d_model)
    ↓ EncoderLayer × N（Self-Attention + FFN + LayerNorm + Residual）
  文脈表現テンソル (batch, seq_len, d_model)
    ↓ （タスク別）
    ├── GPT: output_head → logits (batch, seq_len, vocab_size)
    ├── BERT: cls_output → 分類ヘッド → logits (batch, num_classes)
    └── Seq2Seq: +DecoderLayer → output_proj → logits (batch, tgt_len, vocab_size)
    ↓ CrossEntropyLoss
  スカラー損失 loss
    ↓ .backward() → optimizer.step()
  パラメータが更新される（モデルが上達する）

  ────────────────────────────────────────────
  形状チートシート:
    (batch, seq_len)              : token IDs（整数テンソル）
    (batch, seq_len, d_model)     : 埋め込み・隠れ状態
    (batch, num_heads, seq, d_k)  : Multi-Head Attention の内部
    (batch, seq_len, vocab_size)  : 生成モデルの出力 logit
    (batch, num_classes)          : 分類モデルの出力 logit
    スカラー                       : 損失値
""")

print("デモ完了！ docs/ml_fundamentals.md も合わせて読むと理解が深まります。")
