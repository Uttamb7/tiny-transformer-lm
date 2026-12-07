#!/usr/bin/env python
"""Score arbitrary UTF-8 text with a trained checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tinylm.model import GPT, GPTConfig
from tinylm.tokenizer import ByteLevelBPETokenizer, tokenizer_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


@torch.no_grad()
def score_token_ids(
    model: GPT,
    token_ids: list[int],
    batch_size: int = 64,
    device: str = "cpu",
    prefix_tokens: int = 0,
    include_token_logprobs: bool = False,
) -> dict[str, int | float | str | list[int] | list[float]]:
    if len(token_ids) < 2:
        raise ValueError("text must encode to at least two tokens")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if (
        not isinstance(prefix_tokens, int)
        or isinstance(prefix_tokens, bool)
        or prefix_tokens < 0
        or prefix_tokens >= len(token_ids)
    ):
        raise ValueError("prefix_tokens must be a nonnegative integer smaller than the sequence")
    if any(
        not isinstance(token_id, int)
        or isinstance(token_id, bool)
        or not 0 <= token_id < model.config.vocab_size
        for token_id in token_ids
    ):
        raise ValueError("token IDs must be within the model vocabulary")

    model.eval()
    by_context: dict[int, list[int]] = {}
    first_target = max(1, prefix_tokens)
    for target in range(first_target, len(token_ids)):
        by_context.setdefault(min(target, model.config.block_size), []).append(target)

    logprobs: list[float] = []
    for context_length, targets in by_context.items():
        for offset in range(0, len(targets), batch_size):
            batch_targets = targets[offset : offset + batch_size]
            contexts = [
                token_ids[target - context_length : target] for target in batch_targets
            ]
            x = torch.tensor(contexts, dtype=torch.long, device=device)
            y = torch.tensor(
                [token_ids[target] for target in batch_targets],
                dtype=torch.long,
                device=device,
            )
            logits, _ = model(x)
            selected = F.log_softmax(logits[:, -1, :], dim=-1).gather(1, y[:, None])[:, 0]
            logprobs.extend(selected.tolist())

    total = math.fsum(logprobs)
    mean = total / len(logprobs)
    try:
        perplexity = math.exp(-mean)
    except OverflowError as error:
        raise ValueError("scoring produced a non-finite result") from error
    if not all(math.isfinite(value) for value in (total, mean, perplexity)):
        raise ValueError("scoring produced a non-finite result")
    result: dict[str, int | float | str | list[int] | list[float]] = {
        "num_tokens": len(logprobs),
        "prefix_tokens": prefix_tokens,
        "total_logprob": total,
        "mean_logprob": mean,
        "perplexity": perplexity,
        "block_size": model.config.block_size,
        "method": "max_context",
    }
    if include_token_logprobs:
        result["token_ids"] = token_ids[first_target:]
        result["token_logprobs"] = logprobs
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=REPO_ROOT / "data_raw" / "tinyshakespeare" / "tokenizer.json",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    prefix_source = parser.add_mutually_exclusive_group()
    prefix_source.add_argument(
        "--prefix", help="condition on this text without including its tokens in the score"
    )
    prefix_source.add_argument(
        "--prefix-file", type=Path,
        help="read a UTF-8 conditioning prefix from this file",
    )
    parser.add_argument("--batch-size", type=positive_int, default=64)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument(
        "--include-token-logprobs",
        action="store_true",
        help="include scored token IDs and per-token model log probabilities",
    )
    args = parser.parse_args()

    text = args.text
    if args.text_file is not None:
        try:
            text = args.text_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(f"cannot read --text-file {args.text_file}: {error}")
    assert text is not None

    prefix = args.prefix
    if args.prefix_file is not None:
        try:
            prefix = args.prefix_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(f"cannot read --prefix-file {args.prefix_file}: {error}")

    tokenizer = ByteLevelBPETokenizer.load(args.tokenizer)
    text_ids = tokenizer.encode(text)
    prefix_ids = tokenizer.encode(prefix) if prefix is not None else []
    if prefix is None and len(text_ids) < 2:
        parser.error("text must encode to at least two tokens")
    if prefix is not None and not prefix_ids:
        parser.error("prefix must encode to at least one token")
    if prefix is not None and not text_ids:
        parser.error("text must encode to at least one token")
    token_ids = prefix_ids + text_ids

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = GPTConfig.from_dict(checkpoint["model_config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device)
    if tokenizer.vocab_size != config.vocab_size:
        parser.error(
            f"tokenizer vocabulary size {tokenizer.vocab_size} does not match "
            f"checkpoint vocabulary size {config.vocab_size}"
        )
    if (
        checkpoint.get("tokenizer_sha256") is not None
        and checkpoint["tokenizer_sha256"] != tokenizer_sha256(args.tokenizer)
    ):
        parser.error("tokenizer does not match checkpoint fingerprint")
    try:
        result = score_token_ids(
            model,
            token_ids,
            args.batch_size,
            args.device,
            len(prefix_ids),
            args.include_token_logprobs,
        )
    except ValueError as error:
        parser.error(str(error))
    result["step"] = checkpoint.get("step")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
