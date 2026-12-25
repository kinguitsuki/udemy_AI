"""
generate.py — 学習済み Transformer モデルを使った推論スクリプト

【学習と推論の違い】
学習時:
  - 正解データが必要（教師あり学習）
  - 勾配を計算してパラメータを更新する
  - Dropout が有効（ランダム性でノイズを加える）

推論時:
  - 正解データが不要（入力テキストだけで動く）
  - 勾配計算は不要（@torch.no_grad() で無効化）
  - Dropout を無効化（eval() モードで決定論的に動く）
  - チェックポイントからモデルを復元する

【チェックポイントの構造】
train.py が保存する checkpoint には:
  'model_state' : モデルの全パラメータ（重みのテンソル辞書）
  'tokenizer'   : 語彙の辞書（SimpleTokenizer.to_dict() の出力）
  'args'        : 学習時のハイパーパラメータ（d_model, num_heads など）
が含まれる。

対応タスク:
  - generation    : GPT によるテキスト生成
  - sentiment     : BERT による感情分析（Negative / Positive / Neutral）
  - summarization : Seq2Seq による要約生成
"""

import argparse
import pickle

import torch

from models.gpt import GPT
from models.bert import BERTClassifier
from models.seq2seq import Seq2SeqSummarizer
from data.tokenizer import SimpleTokenizer

# 感情分析の出力ラベルマッピング（クラスインデックス → 人が読める文字列）
SENTIMENT_LABELS = {0: 'Negative', 1: 'Positive', 2: 'Neutral'}


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """
    チェックポイントファイルを読み込み、モデルの重み・トークナイザ・学習引数を返す。

    【map_location の役割】
    GPU で学習したモデルのチェックポイントには CUDA テンソルが含まれることがある。
    CPU 環境で読み込む際に map_location=device を指定することで、
    自動的に適切なデバイスにテンソルが移される。
    これにより「GPU 学習 → CPU 推論」が可能になる。

    Args:
        checkpoint_path: .pt / .pth 形式のチェックポイントファイルパス
        device: ロード先デバイス（CPU / CUDA）

    Returns:
        (model_state_dict, tokenizer, saved_args) のタプル
          model_state_dict: パラメータ名 → テンソルの辞書
          tokenizer       : SimpleTokenizer インスタンス（語彙情報を含む）
          saved_args      : 学習時のハイパーパラメータ辞書

    Raises:
        ValueError: 旧形式、または重み・辞書以外を含むファイルのとき
    """
    # weights_only=True: テンソルと基本型（辞書・文字列・数値など）だけを読む。
    # pickle は読み込むだけで任意のコードを実行できるので、出所の分からない .pt でも
    # コードが動かないように、pickle.loads() は使わない。
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as e:
        raise ValueError(
            f"{checkpoint_path} を安全に読み込めません(重み・辞書以外のものが含まれています)"
        ) from e

    # 旧形式は、トークナイザが pickle のバイト列。安全に読めないので、変換せずに断る
    if not isinstance(checkpoint.get('tokenizer'), dict):
        raise ValueError(
            f"{checkpoint_path} は古い形式のチェックポイントです(トークナイザが pickle)。"
            "今の train.py で学習し直してください"
        )
    tokenizer = SimpleTokenizer.from_dict(checkpoint['tokenizer'])

    # 学習時のハイパーパラメータ（d_model, num_heads, num_layers など）を復元
    # 推論時にまったく同じアーキテクチャのモデルを再構築するために必要
    saved_args = checkpoint['args']

    return checkpoint['model_state'], tokenizer, saved_args


def build_model_from_args(task: str, tokenizer: SimpleTokenizer, saved_args: dict) -> torch.nn.Module:
    """
    タスク名と学習時の引数をもとにモデルを構築して返す。

    【なぜ saved_args が必要か?】
    学習時と推論時でモデルのアーキテクチャが完全に一致しないと
    load_state_dict() がエラーになる（パラメータの形状が合わないため）。
    saved_args に学習時の d_model/num_heads 等を保存しておくことで、
    推論時にまったく同じ構造のモデルを再現できる。

    .get(key, default) でデフォルト値を設定しているのは、
    古い形式で保存されたチェックポイントへの後方互換のため。

    Args:
        task      : タスク種別 ('generation' / 'sentiment' / 'summarization')
        tokenizer : 語彙サイズ取得に使用
        saved_args: チェックポイントに保存された学習時の引数辞書

    Returns:
        初期化済みの torch.nn.Module（重みはまだロードされていない状態）
    """
    vocab_size = tokenizer.vocab_size
    # 学習時のアーキテクチャ設定を取得（デフォルト値は fallback 用）
    d_model    = saved_args.get('d_model',    128)
    num_heads  = saved_args.get('num_heads',  4)
    num_layers = saved_args.get('num_layers', 2)
    max_length = saved_args.get('max_length', 64)
    d_ff       = d_model * 4   # 常に d_model × 4（学習時と同じ計算）

    if task == 'generation':
        return GPT(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_layers, d_ff=d_ff, max_len=max_length,
        )
    elif task == 'sentiment':
        return BERTClassifier(
            vocab_size=vocab_size, num_classes=3, d_model=d_model,
            num_heads=num_heads, num_layers=num_layers, d_ff=d_ff, max_len=max_length,
        )
    elif task == 'summarization':
        # PAD/BOS/EOS の ID をモデルに渡してマスク生成と生成制御に使用する
        return Seq2SeqSummarizer(
            vocab_size=vocab_size, d_model=d_model, num_heads=num_heads,
            num_layers=num_layers, d_ff=d_ff, max_len=max_length,
            pad_idx=tokenizer.SPECIAL_TOKENS['<PAD>'],
            bos_idx=tokenizer.SPECIAL_TOKENS['<BOS>'],
            eos_idx=tokenizer.SPECIAL_TOKENS['<EOS>'],
        )
    else:
        raise ValueError(f"Unknown task: {task}")


def run_generation(model: GPT, tokenizer: SimpleTokenizer, text: str, device: torch.device,
                   max_new_tokens: int = 50, temperature: float = 1.0,
                   top_k: int = 50, top_p: float = 0.9) -> str:
    """
    GPT モデルでテキストを自己回帰生成する。

    【推論の流れ】
    1. 入力テキストを BOS 付きでトークン化
    2. model.generate() で自己回帰的にトークンを生成
    3. 生成されたトークン列をテキストにデコード

    【サンプリングパラメータの効果】
    temperature=0.5 : 高確率トークンが選ばれやすい → コヒーレントだが単調
    temperature=1.5 : 低確率トークンも選ばれる → 多様だが意味不明になりやすい
    top_k=10        : 上位 10 件のみから選択 → 安全で読みやすい生成
    top_p=0.95      : 95% の確率をカバーするトークン集合から選択

    Args:
        model          : 学習済み GPT モデル（eval モードに入っていること）
        tokenizer      : 入力テキストのエンコード／デコードに使用
        text           : プロンプト（続きを生成する起点となるテキスト）
        device         : 推論デバイス
        max_new_tokens : 新たに生成するトークンの最大数
        temperature    : サンプリング温度（低い→確実、高い→多様）
        top_k          : Top-k フィルタリングの k
        top_p          : Nucleus Sampling の累積確率閾値

    Returns:
        生成されたテキスト文字列（プロンプト + 生成部分、特殊トークンを除去済み）
    """
    # BOS トークンを先頭に付加してエンコード
    # BOS があることでモデルが「文の始まり」から生成できる
    ids = tokenizer.encode(text, add_bos=True)
    # (1, seq_len) のバッチサイズ=1 のテンソルに変換
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    # generate() は @torch.no_grad() デコレータ付きなので明示的な no_grad は不要
    output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_k=top_k, top_p=top_p,
                                eos_idx=tokenizer.SPECIAL_TOKENS['<EOS>'],
                                pad_idx=tokenizer.SPECIAL_TOKENS['<PAD>'])

    # バッチ次元を落として 1D リストに変換
    # output_ids: (1, seq_len + 生成数) → [0]: (seq_len + 生成数,)  ※ EOS が出れば途中で終わる
    generated = output_ids[0].tolist()
    # skip_special=True で BOS/EOS/PAD などの特殊トークンを除外してデコード
    return tokenizer.decode(generated, skip_special=True)


def run_sentiment(model: BERTClassifier, tokenizer: SimpleTokenizer, text: str,
                  device: torch.device, max_length: int = 64) -> str:
    """
    BERT 分類モデルで感情ラベルと信頼度を返す。

    【信頼度の計算】
    モデルの出力（logit）を softmax で確率に変換し、
    予測クラスの確率を「信頼度」として表示する。
    softmax の性質上、全クラスの確率の合計は 1 になる。

    Args:
        model      : 学習済み BERTClassifier
        tokenizer  : 入力テキストのエンコード／パディングに使用
        text       : 感情を分析する入力テキスト
        device     : 推論デバイス
        max_length : 入力の最大系列長（学習時と揃える必要がある）

    Returns:
        "Positive (confidence: 92.34%)" 形式の文字列
    """
    # BERT では先頭に [CLS] トークンを付加して分類に使う
    ids = tokenizer.encode(text, add_cls=True, max_length=max_length)

    # max_length に揃えてパディング、Attention Mask も取得
    # attn_mask: PAD 位置が 0 → モデルが PAD を無視する
    padded_ids, attention_mask = tokenizer.pad(ids, max_length)

    # バッチサイズ=1 のテンソルに変換してデバイスに送る
    input_ids = torch.tensor([padded_ids],      dtype=torch.long, device=device)
    attn_mask  = torch.tensor([attention_mask], dtype=torch.long, device=device)

    # 推論時は勾配計算不要 + eval モードで Dropout を無効化
    model.eval()
    with torch.no_grad():
        logits = model(input_ids, attn_mask)   # (1, num_classes)

    # argmax で最も高いロジットのクラスを予測ラベルとする
    pred = logits.argmax(dim=-1).item()

    # softmax で確率に変換して予測クラスの信頼度を取り出す
    # dim=-1 は vocab/class 次元に沿って softmax を計算することを意味する
    confidence = torch.softmax(logits, dim=-1)[0, pred].item()

    # {:.2%} フォーマット: 0.9234 → "92.34%"
    return f"{SENTIMENT_LABELS[pred]} (confidence: {confidence:.2%})"


def run_summarization(model: Seq2SeqSummarizer, tokenizer: SimpleTokenizer, text: str,
                      device: torch.device, max_length: int = 64) -> str:
    """
    Seq2Seq モデルで入力テキストの要約を生成する。

    【推論の流れ】
    1. 原文をトークン化してパディング
    2. model.generate_summary() で貪欲デコードにより要約トークン列を生成
    3. トークン列をテキストにデコード

    【max_length // 2 の理由】
    要約は原文より短くなるのが目的なので、
    最大生成長を入力長の半分に設定している。

    Args:
        model      : 学習済み Seq2SeqSummarizer
        tokenizer  : 入力テキストのエンコード／デコードに使用
        text       : 要約対象の入力テキスト（長文）
        device     : 推論デバイス
        max_length : エンコーダ入力の最大系列長

    Returns:
        生成された要約テキスト（特殊トークンを除去済み）

    Raises:
        ValueError: 入力テキストが空（空白だけ）のとき
    """
    # エンコーダへの入力: パディングのみ（BOS/CLS は不要）
    ids = tokenizer.encode(text, max_length=max_length)
    if not ids:
        raise ValueError("要約する入力テキストが空です")
    padded_ids, _ = tokenizer.pad(ids, max_length)   # Attention Mask は Seq2Seq では不使用
    src = torch.tensor([padded_ids], dtype=torch.long, device=device)

    # 要約の最大長は入力長の半分
    output_ids = model.generate_summary(src, max_length=max_length // 2)

    summary_ids = output_ids[0].tolist()
    return tokenizer.decode(summary_ids, skip_special=True)


def main():
    """
    コマンドライン引数を解析し、指定されたタスクで推論を実行するエントリーポイント。

    使用例:
        # テキスト生成（続きを自由に生成）
        python generate.py --task generation --checkpoint checkpoints/gpt.pt --text "Once upon a time"

        # 感情分析（Positive / Negative / Neutral を判定）
        python generate.py --task sentiment --checkpoint checkpoints/bert.pt --text "I love this!"

        # 要約生成（長文を短く要約）
        python generate.py --task summarization --checkpoint checkpoints/seq2seq.pt \\
            --text "the neural network was trained on a large dataset..."
    """
    parser = argparse.ArgumentParser(
        description='Inference with trained Transformer models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 全タスク共通の必須引数
    parser.add_argument('--task',       type=str,
                        choices=['generation', 'sentiment', 'summarization'],
                        required=True, help='実行するタスクの種別')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='チェックポイントファイルのパス（train.py で保存したもの）')
    parser.add_argument('--text',       type=str, required=True,
                        help='推論に使う入力テキスト')

    # generation タスク専用のサンプリング制御引数
    parser.add_argument('--max_new_tokens', type=int,   default=50,
                        help='[generation] 生成する最大トークン数')
    parser.add_argument('--temperature',    type=float, default=1.0,
                        help='[generation] サンプリング温度（低い→確実、高い→多様、0→argmax）')
    parser.add_argument('--top_k',          type=int,   default=50,
                        help='[generation] Top-k サンプリング: 確率上位 k 件から選択')
    parser.add_argument('--top_p',          type=float, default=0.9,
                        help='[generation] Nucleus Sampling: 累積確率 top_p まで')

    args = parser.parse_args()

    # GPU が利用可能であれば使用する
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- チェックポイント復元 ---
    model_state, tokenizer, saved_args = load_checkpoint(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Vocab size: {tokenizer.vocab_size}, Task: {saved_args.get('task', 'unknown')}")

    # --- モデル再構築 + 重みロード ---
    model = build_model_from_args(args.task, tokenizer, saved_args).to(device)
    # load_state_dict(): 保存済みの重み辞書をモデルのパラメータに読み込む
    # strict=True (デフォルト): パラメータ名が完全に一致しないとエラーになる
    model.load_state_dict(model_state)
    # eval(): Dropout を無効化して決定論的な推論に切り替える
    model.eval()

    print(f"\nInput: {args.text}")
    print("-" * 50)

    # タスクに応じて推論関数を呼び出す
    if args.task == 'generation':
        result = run_generation(model, tokenizer, args.text, device,
                                max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature,
                                top_k=args.top_k, top_p=args.top_p)
        print(f"Generated: {result}")

    elif args.task == 'sentiment':
        # 入力長は学習時の設定に合わせることで正しい Attention Mask が生成される
        max_length = saved_args.get('max_length', 64)
        result = run_sentiment(model, tokenizer, args.text, device, max_length)
        print(f"Sentiment: {result}")

    elif args.task == 'summarization':
        max_length = saved_args.get('max_length', 64)
        result = run_summarization(model, tokenizer, args.text, device, max_length)
        print(f"Summary: {result}")


if __name__ == '__main__':
    main()
