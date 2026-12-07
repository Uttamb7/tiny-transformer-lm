import json
import math
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest
import torch
import torch.nn.functional as F

from tinylm.model import GPT, GPTConfig
from tinylm.tokenizer import ByteLevelBPETokenizer, tokenizer_sha256

score_token_ids = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "score.py")
)["score_token_ids"]


def test_score_token_ids_matches_per_token_max_context() -> None:
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=257, block_size=4, n_layer=1, n_head=1, n_embd=8, dropout=0.5
    )
    model = GPT(config).eval()
    token_ids = [1, 2, 3, 4, 5, 6, 7, 8]
    expected = []
    with torch.no_grad():
        for target in range(1, len(token_ids)):
            context = token_ids[max(0, target - config.block_size) : target]
            logits, _ = model(torch.tensor([context]))
            expected.append(
                F.log_softmax(logits[0, -1], dim=-1)[token_ids[target]].item()
            )

    for batch_size in (1, 2, 8):
        result = score_token_ids(model, token_ids, batch_size, include_token_logprobs=True)
        assert result["num_tokens"] == len(token_ids) - 1
        assert result["prefix_tokens"] == 0
        assert result["total_logprob"] == pytest.approx(math.fsum(expected), rel=1e-7)
        assert result["mean_logprob"] == pytest.approx(
            math.fsum(expected) / len(expected), rel=1e-7
        )
        assert result["perplexity"] == pytest.approx(
            math.exp(-math.fsum(expected) / len(expected)), rel=1e-7
        )
        assert result["method"] == "max_context"
        assert result["token_ids"] == token_ids[1:]
        assert result["token_logprobs"] == pytest.approx(expected, rel=1e-7)
        assert math.fsum(result["token_logprobs"]) == pytest.approx(
            result["total_logprob"], rel=1e-7
        )

    prefix_tokens = 3
    expected_conditional = expected[prefix_tokens - 1 :]
    for batch_size in (1, 3, 8):
        result = score_token_ids(
            model,
            token_ids,
            batch_size,
            prefix_tokens=prefix_tokens,
            include_token_logprobs=True,
        )
        assert result["num_tokens"] == len(token_ids) - prefix_tokens
        assert result["prefix_tokens"] == prefix_tokens
        assert result["total_logprob"] == pytest.approx(
            math.fsum(expected_conditional), rel=1e-7
        )
        assert result["token_ids"] == token_ids[prefix_tokens:]
        assert result["token_logprobs"] == pytest.approx(expected_conditional, rel=1e-7)


def test_score_cli_reads_text_and_validates_inputs(tmp_path: Path) -> None:
    torch.manual_seed(7)
    tokenizer = ByteLevelBPETokenizer.train("ordinary text " * 100, vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=4,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config).eval()
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_config": config.to_dict(),
            "model_state": model.state_dict(),
            "step": 12,
            "tokenizer_sha256": tokenizer_sha256(tokenizer_path),
        },
        checkpoint_path,
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "score.py"
    base = [
        sys.executable,
        str(script),
        "--checkpoint",
        str(checkpoint_path),
        "--tokenizer",
        str(tokenizer_path),
        "--device",
        "cpu",
    ]

    inline = subprocess.run(
        base + ["--text", "abcdefgh", "--batch-size", "3"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert inline.returncode == 0, inline.stderr
    result = json.loads(inline.stdout)
    assert result["step"] == 12
    assert result["num_tokens"] == len(tokenizer.encode("abcdefgh")) - 1
    assert result["prefix_tokens"] == 0
    assert result["method"] == "max_context"
    assert "token_ids" not in result
    assert "token_logprobs" not in result

    text_file = tmp_path / "input.txt"
    text_file.write_text("abcdefgh", encoding="utf-8")
    from_file = subprocess.run(
        base + ["--text-file", str(text_file), "--batch-size", "1"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert from_file.returncode == 0, from_file.stderr
    file_result = json.loads(from_file.stdout)
    for field in ("total_logprob", "mean_logprob", "perplexity"):
        assert file_result[field] == pytest.approx(result[field], rel=1e-7)

    prefix_file = tmp_path / "prefix.txt"
    prefix_file.write_text("abcd", encoding="utf-8")
    conditional = subprocess.run(
        base + [
            "--text", "efgh", "--prefix-file", str(prefix_file), "--batch-size", "2",
            "--include-token-logprobs",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert conditional.returncode == 0, conditional.stderr
    conditional_result = json.loads(conditional.stdout)
    prefix_ids = tokenizer.encode("abcd")
    text_ids = tokenizer.encode("efgh")
    expected_conditional = score_token_ids(
        model, prefix_ids + text_ids, 1, prefix_tokens=len(prefix_ids)
    )
    assert conditional_result["prefix_tokens"] == len(prefix_ids)
    assert conditional_result["num_tokens"] == len(text_ids)
    assert conditional_result["token_ids"] == text_ids
    assert len(conditional_result["token_logprobs"]) == len(text_ids)
    assert math.fsum(conditional_result["token_logprobs"]) == pytest.approx(
        conditional_result["total_logprob"], rel=1e-7
    )
    for field in ("total_logprob", "mean_logprob", "perplexity"):
        assert conditional_result[field] == pytest.approx(
            expected_conditional[field], rel=1e-6
        )

    inline_prefix = subprocess.run(
        base + ["--text", "efgh", "--prefix", "abcd", "--batch-size", "1"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert inline_prefix.returncode == 0, inline_prefix.stderr
    assert json.loads(inline_prefix.stdout)["total_logprob"] == pytest.approx(
        conditional_result["total_logprob"], rel=1e-6
    )

    short = subprocess.run(
        base + ["--text", "a"], capture_output=True, text=True, timeout=30
    )
    assert short.returncode == 2
    assert "at least two tokens" in short.stderr

    invalid_batch = subprocess.run(
        base + ["--text", "ab", "--batch-size", "0"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert invalid_batch.returncode == 2
    assert "positive integer" in invalid_batch.stderr

    empty_prefix = subprocess.run(
        base + ["--text", "ab", "--prefix", ""],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert empty_prefix.returncode == 2
    assert "prefix must encode to at least one token" in empty_prefix.stderr
