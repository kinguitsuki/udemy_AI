"""train.py とデモを、実際に最後まで動かすテスト。"""
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import generate
import train

SMALL = ["--epochs", "2", "--d_model", "16", "--num_heads", "2", "--num_layers", "1", "--max_length", "32"]


def run_train(path: Path, *extra: str) -> tuple[list[dict], dict]:
    history = train.main([*SMALL, "--save_path", str(path), *extra])
    return history, torch.load(path, weights_only=True, map_location="cpu")["model_state"]


@pytest.mark.parametrize("task", ["generation", "sentiment", "summarization"])
def test_train_then_load_and_infer(tmp_path, task):
    history, _ = run_train(tmp_path / "m.pt", "--task", task)
    assert len(history) == 2
    assert all(h["train_loss"] > 0 and h["val_loss"] > 0 for h in history)
    state, tok, args = generate.load_checkpoint(str(tmp_path / "m.pt"), torch.device("cpu"))
    model = generate.build_model_from_args(task, tok, args)
    model.load_state_dict(state)
    run = {"generation": generate.run_generation, "sentiment": generate.run_sentiment,
           "summarization": generate.run_summarization}[task]
    limit = {} if task == "generation" else {"max_length": args["max_length"]}
    assert isinstance(run(model, tok, "the neural network was good", torch.device("cpu"), **limit), str)


def test_same_seed_reproduces_training_and_other_seed_does_not(tmp_path):
    torch.manual_seed(111)                                             # 呼び出し前の乱数の状態に左右されない
    h1, s1 = run_train(tmp_path / "a.pt", "--seed", "0")
    torch.manual_seed(222)
    h2, s2 = run_train(tmp_path / "b.pt", "--seed", "0")
    h3, _ = run_train(tmp_path / "c.pt", "--seed", "1")
    assert h1 == h2 and all(torch.equal(s1[k], s2[k]) for k in s1)
    assert h1 != h3


def test_split_is_disjoint_and_covers_everything():
    train_set, val_set = train.split_dataset(list(range(15)), 0.2, seed=0)
    assert len(train_set) == 12 and len(val_set) == 3
    assert sorted([*train_set, *val_set]) == list(range(15))
    torch.manual_seed(999)                                             # 分け方は、ほかの乱数の状態に左右されない
    again, _ = train.split_dataset(list(range(15)), 0.2, seed=0)
    assert list(again) == list(train_set)
    assert train.split_dataset([1, 2], 0.0, seed=0) == ([1, 2], None)


@pytest.mark.parametrize("data, ratio", [([1, 2, 3], 1.0), ([1, 2, 3], -0.1), ([1], 0.2)])
def test_split_rejects_impossible_ratio(data, ratio):
    with pytest.raises(ValueError):
        train.split_dataset(data, ratio, seed=0)


def test_validation_loss_does_not_depend_on_batch_size_and_does_not_train():
    args = train.argparse.Namespace(max_length=16, d_model=16, num_heads=2, num_layers=1)
    tok, dataset = train.build_tokenizer_and_dataset("generation", train.get_sample_data("generation"), args)
    torch.manual_seed(0)
    model = train.build_model("generation", tok, args)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    losses = [train.evaluate(model, train.DataLoader(dataset, batch_size=b), criterion,
                             torch.device("cpu"), "generation") for b in (1, 4, 15)]
    assert max(losses) - min(losses) < 1e-4
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_all_sources_compile_without_warnings():
    """不正なエスケープ(\\u や \\w)は、SyntaxError や SyntaxWarning になる。"""
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


@pytest.mark.parametrize("encoding", ["utf-8", "cp932"])
def test_demo_runs_to_the_end(encoding):
    """cp932 は、日本語 Windows で出力をファイルへ流したときの文字コード。"""
    result = subprocess.run([sys.executable, str(ROOT / "examples" / "step_by_step_demo.py")],
                            capture_output=True, env={**os.environ, "PYTHONIOENCODING": encoding})
    assert result.returncode == 0, result.stderr.decode(encoding, "replace")
    assert "デモ完了" in result.stdout.decode(encoding)
