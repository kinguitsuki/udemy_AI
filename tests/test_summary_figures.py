"""『実装まとめ』の数値(docs/data/implementation_summary.json)と、図のスクリプトの部品のテスト。"""
import json
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from scripts import make_summary_figures as summary


def test_saved_parameter_counts_match_the_current_code():
    """モデルの構造を変えたら失敗する = doc の表と図を作り直す合図。"""
    saved = json.loads(summary.DATA.read_text(encoding="utf-8"))["params"]
    assert summary.measure_params() == saved


def test_parameter_breakdown_adds_up():
    for d in summary.measure_params().values():
        assert sum(sum(parts.values()) for parts in d["rows"].values()) == d["total"]


def test_recorded_attention_is_causal_and_hooks_are_removed():
    model, _ = summary.default_model("generation")
    ids = torch.arange(10, 16).unsqueeze(0)
    with summary.record_attention(model) as weights, torch.no_grad():
        model(ids)
    assert len(weights) == 2 and all(w.shape == (4, 6, 6) for w in weights)
    for w in weights:
        assert torch.all(w.triu(1) == 0)
        assert torch.allclose(w.sum(-1), torch.ones(4, 6))
    model(ids)
    assert len(weights) == 2


def test_lora_on_gpt_trains_only_lora_and_keeps_the_output():
    model, _ = summary.default_model("generation")
    ids = torch.tensor([[1, 20, 30]])
    with torch.no_grad():
        before = model(ids)
        assert summary.add_lora(model, r=8) == 4 * 8 * (128 + 128)   # 2 層 × (W_q, W_v)
        assert torch.equal(model(ids), before)
    assert {n.split(".")[-1] for n, p in model.named_parameters() if p.requires_grad} == {"A", "B"}


@pytest.mark.parametrize("doc", ["docs/implementation_summary.md", "docs/en/implementation_summary.md"])
def test_summary_doc_uses_every_figure_and_no_missing_one(doc):
    path = ROOT / doc
    used = {(path.parent / p).resolve() for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8"))}
    folder = ROOT / "docs" / "img" / ("en" if "/en/" in doc else "")
    assert all(p.exists() for p in used)
    assert {p.resolve() for p in folder.glob("impl_*.png")} <= used
