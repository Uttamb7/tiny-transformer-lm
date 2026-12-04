#!/usr/bin/env python
"""Generate text from a trained checkpoint.

The checkpoint stores its own model_config, so generation is always
consistent with the exact architecture it was trained with -- no separate
config file to keep in sync."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tinylm.model import GPT, GPTConfig
from tinylm.tokenizer import ByteLevelBPETokenizer, tokenizer_sha256

REPO_ROOT = Path(__file__).resolve().parent.parent


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return parsed


def parse_logit_bias(value: str) -> tuple[int, float]:
    try:
        token, bias = value.split("=", 1)
        parsed = (int(token), float(bias))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be TOKEN_ID=finite_bias") from error
    if parsed[0] < 0 or not math.isfinite(parsed[1]):
        raise argparse.ArgumentTypeError("must be TOKEN_ID=finite_bias")
    return parsed


def load_model(checkpoint_path: Path, device: str) -> tuple[GPT, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = GPTConfig.from_dict(ckpt["model_config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def trim_at_stop(ids: list[int], prompt_length: int, stops: list[list[int]]) -> list[int]:
    end = len(ids)
    for stop in stops:
        for start in range(prompt_length, len(ids) - len(stop) + 1):
            if ids[start : start + len(stop)] == stop:
                end = min(end, start + len(stop))
                break
    return ids[:end]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    default_tokenizer = REPO_ROOT / "data_raw" / "tinyshakespeare" / "tokenizer.json"
    parser.add_argument("--tokenizer", type=Path, default=default_tokenizer)
    prompt_source = parser.add_mutually_exclusive_group()
    prompt_source.add_argument("--prompt", type=str)
    prompt_source.add_argument(
        "--prompt-file", type=Path,
        help="read the prompt from a UTF-8 file instead of --prompt",
    )
    parser.add_argument(
        "--allowed-special", action="append", default=[], metavar="TOKEN",
        help="reserved tokenizer token to recognize in the prompt (repeatable)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument(
        "--num-samples", type=positive_int, default=1,
        help="number of completions to generate in one batch",
    )
    parser.add_argument(
        "--best-of", type=positive_int, default=None,
        help="sample this many candidates and return the highest cumulative log-probability",
    )
    parser.add_argument(
        "--best-of-score", choices=("sum", "mean"), default=None,
        help="rank --best-of candidates by summed (default) or mean token log-probability",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--min-p", type=float, default=None,
        help="discard tokens below this fraction of the most likely token",
    )
    parser.add_argument(
        "--typical-p", type=float, default=None,
        help="keep locally typical tokens up to this probability mass",
    )
    parser.add_argument(
        "--logit-bias", action="append", type=parse_logit_bias, default=[],
        metavar="TOKEN_ID=BIAS", help="add a finite bias to a vocabulary token (repeatable)",
    )
    parser.add_argument(
        "--repetition-penalty", type=float, default=1.0,
        help="reduce logits for tokens already present in the sequence (must be >= 1)",
    )
    parser.add_argument(
        "--frequency-penalty", type=float, default=0.0,
        help="subtract a penalty for every prior occurrence of a token",
    )
    parser.add_argument(
        "--presence-penalty", type=float, default=0.0,
        help="subtract a penalty once from every token already present",
    )
    parser.add_argument(
        "--no-repeat-ngram-size", type=positive_int, default=None,
        help="prevent generation from repeating an n-gram of this size",
    )
    parser.add_argument(
        "--suppress-special", action="append", default=[], metavar="TOKEN",
        help="forbid a tokenizer special token during generation (repeatable)",
    )
    parser.add_argument(
        "--suppress-text", action="append", default=[], metavar="TEXT",
        help="forbid completing this generated token sequence (repeatable)",
    )
    parser.add_argument(
        "--eos-token", type=str, default=None,
        help="stop after generating this tokenizer special token (e.g. <|endoftext|>)",
    )
    parser.add_argument(
        "--stop", action="append", default=[], metavar="TEXT",
        help="stop after generating this text (repeatable)",
    )
    parser.add_argument(
        "--min-new-tokens", type=nonnegative_int, default=0,
        help="minimum tokens to generate before --eos-token can stop a sample",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--greedy", action="store_true",
        help="always choose the highest-logit eligible token instead of sampling",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="write checkpoint metadata and completions as one JSON object",
    )
    parser.add_argument(
        "--include-token-ids", action="store_true",
        help="include displayed token IDs in --json output",
    )
    parser.add_argument(
        "--include-logprobs", action="store_true",
        help="include constrained continuation token log probabilities with JSON token IDs",
    )
    parser.add_argument(
        "--continuation-only", action="store_true",
        help="omit the prompt from generated output",
    )
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", type=str, default=default_device)
    args = parser.parse_args()

    if args.include_token_ids and not args.json:
        parser.error("--include-token-ids requires --json")
    if args.include_logprobs and not args.include_token_ids:
        parser.error("--include-logprobs requires --include-token-ids")
    if args.best_of is not None and args.best_of < args.num_samples:
        parser.error("--best-of must be at least --num-samples")
    if args.best_of is not None and args.greedy:
        parser.error("--best-of requires stochastic generation")
    if args.best_of is not None and args.max_new_tokens < 1:
        parser.error("--best-of requires at least one new token")
    if args.best_of_score is not None and args.best_of is None:
        parser.error("--best-of-score requires --best-of")
    logit_bias = dict(args.logit_bias)
    if len(logit_bias) != len(args.logit_bias):
        parser.error("duplicate --logit-bias token ID")

    prompt = args.prompt if args.prompt is not None else "\n"
    if args.prompt_file is not None:
        try:
            prompt = args.prompt_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as error:
            parser.error(f"cannot read --prompt-file {args.prompt_file}: {error}")

    tokenizer = ByteLevelBPETokenizer.load(args.tokenizer)
    if args.eos_token is not None and args.eos_token not in tokenizer.special_tokens:
        parser.error(f"unknown special token: {args.eos_token!r}")
    unknown_suppressed = set(args.suppress_special) - tokenizer.special_tokens.keys()
    if unknown_suppressed:
        parser.error(f"unknown special token: {min(unknown_suppressed)!r}")
    if args.min_new_tokens > args.max_new_tokens:
        parser.error("--min-new-tokens must not exceed --max-new-tokens")
    if args.min_new_tokens and args.eos_token is None:
        parser.error("--min-new-tokens requires --eos-token")
    eos_token_id = tokenizer.special_tokens.get(args.eos_token)
    try:
        prompt_ids = tokenizer.encode(prompt, allowed_special=args.allowed_special)
        stop_sequences = [
            tokenizer.encode(stop, allowed_special=args.allowed_special) for stop in args.stop
        ]
        suppress_sequences = [
            tokenizer.encode(text, allowed_special=args.allowed_special)
            for text in args.suppress_text
        ]
    except ValueError as error:
        parser.error(str(error))
    if any(not sequence for sequence in stop_sequences):
        parser.error("--stop values must encode to at least one token")
    if any(not sequence for sequence in suppress_sequences):
        parser.error("--suppress-text values must encode to at least one token")
    model, ckpt = load_model(args.checkpoint, args.device)
    if tokenizer.vocab_size != model.config.vocab_size:
        parser.error(
            "tokenizer vocabulary size "
            f"{tokenizer.vocab_size} does not match checkpoint vocabulary size "
            f"{model.config.vocab_size}"
        )
    if (
        ckpt.get("tokenizer_sha256") is not None
        and ckpt["tokenizer_sha256"] != tokenizer_sha256(args.tokenizer)
    ):
        parser.error("tokenizer does not match checkpoint fingerprint")
    generator = (
        torch.Generator(device=torch.device(args.device)).manual_seed(args.seed)
        if args.seed is not None
        else None
    )

    if not args.json:
        print(f"loaded checkpoint from step {ckpt['step']} (val_loss={ckpt['val_loss']:.4f})")

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=args.device).repeat(
        args.best_of or args.num_samples, 1
    )

    try:
        generated = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            typical_p=args.typical_p,
            eos_token_id=eos_token_id,
            min_new_tokens=args.min_new_tokens,
            logit_bias=logit_bias,
            repetition_penalty=args.repetition_penalty,
            frequency_penalty=args.frequency_penalty,
            presence_penalty=args.presence_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            suppress_token_ids=[
                tokenizer.special_tokens[token] for token in args.suppress_special
            ],
            suppress_sequences=suppress_sequences,
            stop_sequences=stop_sequences,
            do_sample=not args.greedy,
            generator=generator,
            return_logprobs=args.include_logprobs or args.best_of is not None,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.include_logprobs or args.best_of is not None:
        assert isinstance(generated, tuple)
        out_ids, generated_logprobs = generated
    else:
        assert isinstance(generated, torch.Tensor)
        out_ids, generated_logprobs = generated, None
    display_stops = [*stop_sequences]
    if eos_token_id is not None:
        display_stops.append([eos_token_id])
    selected_rows = list(range(len(out_ids)))
    if args.best_of is not None:
        assert generated_logprobs is not None
        def candidate_score(row: int) -> float:
            continuation_length = (
                len(trim_at_stop(out_ids[row].tolist(), len(prompt_ids), display_stops))
                - len(prompt_ids)
            )
            total = sum(generated_logprobs[row][:continuation_length])
            return total / continuation_length if args.best_of_score == "mean" else total

        selected_rows.sort(
            key=lambda row: -candidate_score(row)
        )
        selected_rows = selected_rows[: args.num_samples]
    decoded = []
    displayed_ids = []
    displayed_logprobs: list[list[float | None]] = []
    for row_number in selected_rows:
        row = out_ids[row_number]
        ids = trim_at_stop(row.tolist(), len(prompt_ids), display_stops)
        continuation_length = len(ids) - len(prompt_ids)
        scores = (
            generated_logprobs[row_number][:continuation_length]
            if generated_logprobs is not None else []
        )
        aligned_scores: list[float | None] = []
        if args.continuation_only:
            ids = ids[len(prompt_ids):]
        else:
            aligned_scores.extend([None] * len(prompt_ids))
        aligned_scores.extend(scores)
        displayed_ids.append(ids)
        displayed_logprobs.append(aligned_scores)
        decoded.append(tokenizer.decode(ids))
    if args.json:
        result = {
            "step": ckpt["step"],
            "val_loss": ckpt["val_loss"],
            "completions": decoded,
        }
        if args.include_token_ids:
            result["token_ids"] = displayed_ids
        if args.include_logprobs:
            result["token_logprobs"] = displayed_logprobs
        print(json.dumps(result, ensure_ascii=False))
    elif args.num_samples == 1:
        print(decoded[0])
    else:
        for sample, text in enumerate(decoded, 1):
            print(f"--- sample {sample} ---")
            print(text)


if __name__ == "__main__":
    main()
