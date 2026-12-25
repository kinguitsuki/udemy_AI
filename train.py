"""
train.py — Transformer ベースの NLP モデルを学習するスクリプト

【全体フロー】
1. コマンドライン引数を解析（タスク・ハイパーパラメータ）
2. サンプルデータを取得
3. トークナイザを構築し、Dataset を作成（学習用と検証用に分ける）
4. DataLoader でバッチ処理の設定
5. モデルを構築してデバイスに移動
6. AdamW + CosineAnnealingLR でオプティマイザ・スケジューラ設定
7. 学習ループ（エポック × バッチ。エポックごとに検証損失も出す）
8. チェックポイントを保存（モデル重み + トークナイザ + ハイパーパラメータ）

対応タスク:
  - generation    : GPT による次トークン予測（テキスト生成）
  - sentiment     : BERT による感情分析（3 クラス分類）
  - summarization : Seq2Seq による要約生成

使用例:
    python train.py --task generation --epochs 20 --save_path checkpoints/gpt.pt
    python train.py --task sentiment  --epochs 10 --save_path checkpoints/bert.pt
    python train.py --task summarization --epochs 15 --save_path checkpoints/seq2seq.pt
    python train.py --task generation --seed 0 --val_ratio 0.2   # 乱数シードと検証用の割合を指定
"""

import argparse
import os
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split

from data.tokenizer import SimpleTokenizer
from data.dataset import TextGenerationDataset, SentimentDataset, SummarizationDataset
from models.gpt import GPT
from models.bert import BERTClassifier
from models.seq2seq import Seq2SeqSummarizer


def get_sample_data(task: str) -> dict:
    """
    タスクに対応したサンプルデータを返す。

    【本番への移行時】
    この関数を外部ファイル読み込みに置き換えることを想定している。
    例: CSV/JSON ファイル、HuggingFace datasets ライブラリ

    各タスクに必要なキー構成:
      generation    : {'texts': [...]}
      sentiment     : {'texts': [...], 'labels': [...]}
      summarization : {'src_texts': [...], 'tgt_texts': [...]}
    """
    if task == 'generation':
        # 英語の有名な文章・格言・技術的な文章をサンプルとして使用
        # 多様なスタイルを混ぜることで語彙が豊富になる
        texts = [
            "the quick brown fox jumps over the lazy dog",
            "to be or not to be that is the question",
            "all that glitters is not gold",
            "a journey of a thousand miles begins with a single step",
            "in the beginning was the word and the word was with god",
            "it was the best of times it was the worst of times",
            "call me ishmael some years ago never mind how long precisely",
            "it is a truth universally acknowledged that a single man in possession of a good fortune",
            "the sky above the port was the color of television tuned to a dead channel",
            "once upon a time there was a little girl who lived in the forest",
            "the old man sat by the river watching the fish swim by",
            "science is the organized study of nature and the universe",
            "machine learning allows computers to learn from data without being explicitly programmed",
            "deep learning uses neural networks with many layers to learn representations",
            "natural language processing enables computers to understand human language",
        ]
        return {'texts': texts}

    elif task == 'sentiment':
        texts = [
            "this movie was absolutely wonderful and i loved every moment",   # Positive
            "terrible experience would not recommend to anyone",               # Negative
            "it was okay nothing special but not bad either",                  # Neutral
            "amazing performance by the lead actor truly outstanding",         # Positive
            "boring and predictable i fell asleep halfway through",            # Negative
            "pretty average film some good parts some bad parts",              # Neutral
            "one of the best books i have ever read highly recommend",         # Positive
            "waste of time and money very disappointed",                        # Negative
            "decent enough for a casual watch",                                 # Neutral
            "brilliant masterpiece that changed my perspective completely",     # Positive
            "awful script and poor acting avoid at all costs",                  # Negative
            "mediocre at best nothing memorable",                               # Neutral
            "exceeded all my expectations absolutely fantastic",                # Positive
            "not worth watching complete disappointment",                       # Negative
            "fine for what it is a solid middle ground",                        # Neutral
        ]
        # ラベル対応: 0=Negative, 1=Positive, 2=Neutral
        # 上のコメントに対応するラベルリスト（1,0,2 の繰り返しパターン）
        labels = [1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2]
        return {'texts': texts, 'labels': labels}

    elif task == 'summarization':
        src_texts = [
            "the neural network was trained on a large dataset of text and achieved state of the art performance on several benchmarks",
            "scientists discovered a new species of deep sea fish in the pacific ocean that has bioluminescent properties",
            "the stock market experienced significant volatility today due to concerns about inflation and interest rates",
            "researchers developed a new machine learning algorithm that can detect cancer early with high accuracy",
            "the city council voted to approve the construction of a new public library in the downtown area",
            "a team of astronomers observed a rare astronomical event involving two neutron stars merging together",
            "the pharmaceutical company announced positive results from clinical trials of its new diabetes drug",
            "environmental scientists warned about the increasing rate of deforestation in tropical rainforests worldwide",
            "the government introduced new regulations to limit carbon emissions from industrial facilities and power plants",
            "computer scientists created an artificial intelligence system that can compose music in various styles",
        ]
        tgt_texts = [
            "neural network achieves top performance after training on large text dataset",
            "new bioluminescent fish species found in pacific ocean depths",
            "stock market volatile amid inflation and interest rate concerns",
            "machine learning algorithm detects cancer early with high accuracy",
            "city council approves downtown public library construction",
            "astronomers observe rare neutron star merger event",
            "pharmaceutical company reports positive diabetes drug trial results",
            "scientists warn of accelerating tropical deforestation",
            "government introduces new carbon emission regulations",
            "ai system learns to compose music in multiple styles",
        ]
        return {'src_texts': src_texts, 'tgt_texts': tgt_texts}

    else:
        raise ValueError(f"Unknown task: {task}. 'generation', 'sentiment', 'summarization' のいずれかを指定してください。")


def build_tokenizer_and_dataset(task: str, data: dict, args: argparse.Namespace):
    """
    タスクに応じてトークナイザを構築し、Dataset を返す。

    【要約タスクでソース・ターゲットの語彙を統合する理由】
    エンコーダとデコーダが同じ語彙 ID 空間を共有することで:
    1. "neural" が src でも tgt でも同じ ID になる
    2. 将来的に Weight Tying（埋め込み共有）が可能になる
    3. モデルサイズを削減できる

    もし語彙が異なる場合（翻訳のように言語が違う場合）は
    src と tgt で別々に build_vocab() を呼ぶ設計にする。

    Returns:
        (tokenizer, dataset) のタプル
    """
    tokenizer = SimpleTokenizer()

    if task == 'generation':
        tokenizer.build_vocab(data['texts'])
        dataset = TextGenerationDataset(data['texts'], tokenizer, max_length=args.max_length)
        return tokenizer, dataset

    elif task == 'sentiment':
        tokenizer.build_vocab(data['texts'])
        dataset = SentimentDataset(data['texts'], data['labels'], tokenizer, max_length=args.max_length)
        return tokenizer, dataset

    elif task == 'summarization':
        # ソースとターゲットを合わせて 1 つの語彙を作る（共有語彙）
        all_texts = data['src_texts'] + data['tgt_texts']
        tokenizer.build_vocab(all_texts)
        dataset = SummarizationDataset(
            data['src_texts'], data['tgt_texts'], tokenizer,
            src_max_length=args.max_length,
            tgt_max_length=args.max_length // 2,   # 要約は原文より短いと仮定
        )
        return tokenizer, dataset


def build_model(task: str, tokenizer: SimpleTokenizer, args: argparse.Namespace) -> nn.Module:
    """
    タスクと学習引数からモデルを構築して返す。

    【d_ff = d_model × 4 の根拠】
    原論文（Vaswani 2017）で d_model=512, d_ff=2048 という設定から来ている。
    FFN の中間層を広げることでより複雑な変換を学習できる一方、
    計算量は d_ff に比例して増えるため、バランスを取ったのが 4 倍。

    Returns:
        初期化済みの torch.nn.Module
    """
    vocab_size = tokenizer.vocab_size
    d_ff       = args.d_model * 4   # Transformer の標準的な比率

    if task == 'generation':
        return GPT(
            vocab_size=vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=d_ff,
            max_len=args.max_length,
        )
    elif task == 'sentiment':
        return BERTClassifier(
            vocab_size=vocab_size,
            num_classes=3,         # Negative(0) / Positive(1) / Neutral(2)
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=d_ff,
            max_len=args.max_length,
        )
    elif task == 'summarization':
        return Seq2SeqSummarizer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=d_ff,
            max_len=args.max_length,
            # 特殊トークン ID をモデルに渡してマスク生成に使用する
            pad_idx=tokenizer.SPECIAL_TOKENS['<PAD>'],
            bos_idx=tokenizer.SPECIAL_TOKENS['<BOS>'],
            eos_idx=tokenizer.SPECIAL_TOKENS['<EOS>'],
        )


def set_seed(seed: int) -> None:
    """
    乱数シードを固定する（重みの初期値・Dropout が毎回同じになる）。

    データの分割とシャッフルは、main() で専用の Generator に同じシードを渡して固定する。
    GPU では、シードを固定しても演算の順序の違いで結果がわずかに変わることがある。
    """
    random.seed(seed)
    torch.manual_seed(seed)   # CUDA のシードも同時に設定される


def split_dataset(dataset: Dataset, val_ratio: float, seed: int) -> tuple[Dataset, Dataset | None]:
    """
    Dataset を学習用と検証用に分ける。

    【なぜ分けるか】
    学習に使ったデータの損失だけを見ても、丸暗記（過学習）なのか、
    初めて見るデータにも通用するのか区別できない。検証用は学習に使わず、損失だけを測る。

    【注意】語彙は分割前の全データから作っている。検証用にしか出ない単語は、
    語彙にはあるが一度も学習されないので、その分だけ検証損失は高く出る。

    Args:
        val_ratio : 検証用にする割合（0 以上 1 未満）。0 なら分けない

    Returns:
        (学習用, 検証用) のタプル。val_ratio=0 のとき検証用は None

    Raises:
        ValueError: val_ratio が範囲外、または学習用が 1 件も残らないとき
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio は 0 以上 1 未満にしてください: {val_ratio}")
    if val_ratio == 0.0:
        return dataset, None
    n_val   = max(1, round(len(dataset) * val_ratio))   # 少なくとも 1 件は検証に回す
    n_train = len(dataset) - n_val
    if n_train < 1:
        raise ValueError(f"学習用のデータが残りません(全 {len(dataset)} 件, val_ratio={val_ratio})")
    train_set, val_set = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(seed)
    )
    return train_set, val_set


def compute_loss(model: nn.Module, batch: list, criterion: nn.Module,
                 device: torch.device, task: str) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1 バッチの損失と、その正解ラベルを返す（学習と検証で共通）。

    バッチの構造がタスクごとに異なるため、task で分岐する。
    """
    if task == 'generation':
        input_ids, target_ids = [b.to(device) for b in batch]
        logits = model(input_ids)   # (batch, seq_len, vocab_size)
        # CrossEntropyLoss は (N, C) と (N,) の形を期待するため平坦化
        # (batch * seq_len, vocab_size) vs (batch * seq_len,)
        return criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1)), target_ids

    elif task == 'sentiment':
        input_ids, attention_mask, labels = [b.to(device) for b in batch]
        logits = model(input_ids, attention_mask)   # (batch, num_classes)
        # 分類タスクは系列ではなくバッチ単位のラベルなので平坦化不要
        return criterion(logits, labels), labels

    elif task == 'summarization':
        src, tgt_input, tgt_target = [b.to(device) for b in batch]
        logits = model(src, tgt_input)   # (batch, tgt_len, vocab_size)
        return criterion(logits.view(-1, logits.size(-1)), tgt_target.view(-1)), tgt_target

    else:
        raise ValueError(f"Unknown task: {task}")


def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: torch.optim.Optimizer,
                criterion: nn.Module, device: torch.device, task: str) -> float:
    """
    1 エポック分の学習を実行し、平均損失を返す。

    【学習ループの各ステップ】
    1. optimizer.zero_grad()  : 前バッチの勾配をリセット（累積しないように）
    2. モデルのフォワードパス : logits を計算
    3. criterion(logits, labels): 損失を計算
    4. loss.backward()        : 誤差逆伝播で各パラメータの勾配を計算
    5. clip_grad_norm_()      : 勾配クリッピングで勾配爆発を防止
    6. optimizer.step()       : 勾配を使ってパラメータを更新

    Args:
        model      : 学習対象のモデル（model.train() で学習モードに入れる）
        dataloader : バッチを供給する DataLoader
        optimizer  : パラメータ更新に使うオプティマイザ
        criterion  : 損失関数
        device     : 計算デバイス（CPU or CUDA）
        task       : タスク種別（バッチの構造がタスクごとに異なるため分岐が必要）

    Returns:
        エポック全体の平均損失（各バッチの損失の平均）
    """
    # model.train(): Dropout や BatchNorm を学習モードに切り替える
    # eval() との違い: Dropout は学習時のみランダムにニューロンを無効化する
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        # 勾配の初期化（PyTorch は勾配を累積するので毎バッチリセットが必要）
        optimizer.zero_grad()

        loss, _ = compute_loss(model, batch, criterion, device, task)

        # 誤差逆伝播: 計算グラフを逆向きに辿って各パラメータの勾配を計算
        loss.backward()

        # 勾配クリッピング: 全パラメータの勾配の L2 ノルムを max_norm=1.0 に制限
        # 【なぜ必要か?】
        # 深いネットワークでは勾配が層を逆伝播するうちに指数的に大きくなることがある（勾配爆発）。
        # ノルムが 1.0 を超えた場合に全勾配を一様にスケールダウンすることで安定した学習を保つ。
        # max_norm=1.0 は Transformer の学習でよく使われる値。
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # パラメータを更新（勾配の方向に少しずつ動かす）
        optimizer.step()
        total_loss += loss.item()   # .item() で Python スカラーに変換（メモリ節約）

    # バッチ数で割って平均損失を返す
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module,
             device: torch.device, task: str) -> float:
    """
    検証データの平均損失を返す（パラメータは更新しない）。

    criterion はバッチ内の平均を返すので、損失を数えた正解の個数で重み付けして合計する。
    こうすると、結果がバッチの区切り方に左右されない。
    """
    model.eval()   # Dropout を無効化
    ignore_index = criterion.ignore_index   # 指定しない場合も -100 が入っている
    total_loss, total_count = 0.0, 0
    for batch in dataloader:
        loss, targets = compute_loss(model, batch, criterion, device, task)
        count = int((targets != ignore_index).sum())
        total_loss  += loss.item() * count
        total_count += count
    return total_loss / total_count


def main(argv: list[str] | None = None) -> list[dict]:
    """
    コマンドライン引数を解析し、学習ループを実行してチェックポイントを保存する。

    【引数の設計方針】
    - タスク固有の設定は --task で分岐
    - モデルアーキテクチャは全タスク共通（GPT/BERT/Seq2Seq で同じ引数を再利用）
    - 学習率・バッチサイズ・エポック数は基本的なハイパーパラメータとして公開

    Args:
        argv: 引数のリスト。None ならコマンドラインから読む（テストから呼ぶときに渡す）

    Returns:
        エポックごとの {'epoch', 'train_loss', 'val_loss'}。検証しない場合 val_loss は None
    """
    parser = argparse.ArgumentParser(
        description='Train Transformer-based NLP models',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter  # デフォルト値をヘルプに表示
    )

    # --- タスク・学習ループ制御 ---
    parser.add_argument('--task',       type=str,
                        choices=['generation', 'sentiment', 'summarization'],
                        default='generation', help='学習するタスクの種別')
    parser.add_argument('--epochs',     type=int,   default=10,    help='学習エポック数')
    parser.add_argument('--batch_size', type=int,   default=4,     help='バッチサイズ（GPUメモリに応じて調整）')
    parser.add_argument('--lr',         type=float, default=1e-4,
                        help='学習率。大きすぎると Loss が NaN になることがある')

    parser.add_argument('--seed',       type=int,   default=42,
                        help='乱数シード（初期値・分割・シャッフル・Dropout を固定する）')
    parser.add_argument('--val_ratio',  type=float, default=0.2,
                        help='検証用に取り分ける割合（0 で検証なし。全データで学習する）')

    # --- モデルアーキテクチャ ---
    # 注意: d_model は num_heads で割り切れる必要がある（Multi-Head Attention の制約）
    parser.add_argument('--d_model',    type=int, default=128,
                        help='埋め込み次元（num_heads の倍数であること）')
    parser.add_argument('--num_heads',  type=int, default=4,   help='Attention ヘッド数')
    parser.add_argument('--num_layers', type=int, default=2,   help='Transformer 層の積み重ね数')
    parser.add_argument('--max_length', type=int, default=64,  help='最大系列長')

    # --- 出力先 ---
    parser.add_argument('--save_path', type=str, default='checkpoint.pt',
                        help='チェックポイントの保存先パス（ディレクトリは自動作成）')

    args = parser.parse_args(argv)
    set_seed(args.seed)

    # GPU が利用可能であれば CUDA を使用する（なければ CPU にフォールバック）
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Task: {args.task}")

    # --- データ準備 ---
    data = get_sample_data(args.task)
    tokenizer, dataset = build_tokenizer_and_dataset(args.task, data, args)
    print(f"Vocab size: {tokenizer.vocab_size}")
    train_set, val_set = split_dataset(dataset, args.val_ratio, args.seed)
    print(f"Dataset size: {len(dataset)} (train: {len(train_set)}, val: {len(val_set) if val_set else 0})")

    # DataLoader: バッチ処理・シャッフル・並列ロードを自動管理
    # shuffle=True: 毎エポックでデータの順序をランダム化して過学習を防ぐ
    # drop_last=False: 端数バッチ（batch_size に満たない最後のバッチ）も使用する
    # generator: シャッフルの順序もシードで固定する
    dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=False,
                            generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size) if val_set else None

    # --- モデル構築 ---
    model = build_model(args.task, tokenizer, args).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")   # カンマ区切りで読みやすく表示

    # --- オプティマイザ ---
    # AdamW: Adam + Weight Decay（L2 正則化）
    # 【Adam との違い】
    # Adam は勾配の適応的な学習率を使うが、weight_decay が正則化として機能しにくい問題がある。
    # AdamW は weight_decay をパラメータ更新に直接適用することで正しい L2 正則化を実現。
    # Transformer の学習では AdamW が実質的な標準となっている。
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    # --- 学習率スケジューラ ---
    # CosineAnnealingLR: 学習率をコサイン曲線に沿って T_max エポックかけて η_min（デフォルト=0）まで下げる
    # 【なぜコサイン減衰?】
    # 学習の序盤は大きな学習率で素早く良い領域に移動し、
    # 終盤は小さな学習率で細かく最適化するという直感に合致する。
    # ウォームアップなしで使えるシンプルさも利点。
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- 損失関数 ---
    pad_idx = tokenizer.SPECIAL_TOKENS['<PAD>']
    if args.task == 'sentiment':
        # 分類タスク: バッチ内の各サンプルに 1 ラベルなので標準の CrossEntropy を使う
        criterion = nn.CrossEntropyLoss()
    else:
        # 生成・要約タスク: PAD トークンの位置の損失を無視する
        # 【なぜ ignore_index が必要か?】
        # パディング部分は「意味のない」トークンなので、
        # その位置での予測誤りを損失に含めるべきでない。
        # ignore_index=pad_idx で PAD 位置をスキップして正確な損失を計算できる。
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    # --- 学習ループ ---
    history = []
    for epoch in range(1, args.epochs + 1):
        avg_loss = train_epoch(model, dataloader, optimizer, criterion, device, args.task)
        scheduler.step()   # エポックごとに学習率を更新
        val_loss = evaluate(model, val_loader, criterion, device, args.task) if val_loader else None
        val_text = f" | Val Loss: {val_loss:.4f}" if val_loss is not None else ""
        print(f"Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.4f}{val_text} | LR: {scheduler.get_last_lr()[0]:.6f}")
        history.append({'epoch': epoch, 'train_loss': avg_loss, 'val_loss': val_loss})

    # --- チェックポイント保存 ---
    # 保存先ディレクトリが存在しない場合は自動作成（exist_ok=True でエラーを無視）
    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        # モデルの重み: state_dict はパラメータ名 → テンソルの辞書
        'model_state': model.state_dict(),
        # トークナイザ: 語彙を普通の辞書で保存（推論時に復元するため）
        # pickle にすると読み込み時に任意のコードを実行できてしまうので使わない
        'tokenizer':   tokenizer.to_dict(),
        # 学習時のハイパーパラメータ: 推論時に同じアーキテクチャを再現するために保存
        # vars(args) で argparse.Namespace を辞書に変換
        'args':        vars(args),
    }
    torch.save(checkpoint, args.save_path)
    print(f"Checkpoint saved to: {args.save_path}")
    return history


if __name__ == '__main__':
    main()
