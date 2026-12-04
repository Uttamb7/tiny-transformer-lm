import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path

import pytest
import torch

from tinylm.model import GPT, GPTConfig
from tinylm.tokenizer import ByteLevelBPETokenizer, tokenizer_sha256

generate_cli = run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "generate.py")
)


def test_generate_cli_reads_prompt_file_exactly_and_preserves_default(
    tmp_path, monkeypatch
) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    prompt_path = tmp_path / "prompt.txt"
    expected = "First line\r\nSecond line\n"
    prompt_path.write_bytes(expected.encode("utf-8"))
    captured = []

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            captured.append(idx[0].tolist())
            return idx

    monkeypatch.setitem(
        generate_cli["main"].__globals__,
        "load_model",
        lambda checkpoint_path, device: (Model(), {"step": 0, "val_loss": 0.0}),
    )
    base = [
        "generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
        "--tokenizer", str(tokenizer_path), "--device", "cpu",
    ]
    for extra in (["--prompt-file", str(prompt_path)], []):
        monkeypatch.setattr(sys, "argv", base + extra)
        generate_cli["main"]()

    assert tokenizer.decode(captured[0]) == expected
    assert tokenizer.decode(captured[1]) == "\n"


@pytest.mark.parametrize("case", ["exclusive", "missing", "invalid-utf8"])
def test_generate_cli_rejects_invalid_prompt_files_before_loading(
    tmp_path: Path, case: str
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
    prompt_path = tmp_path / "prompt.txt"
    arguments = [
        sys.executable, str(script), "--checkpoint", str(tmp_path / "missing.pt")
    ]
    if case == "exclusive":
        prompt_path.write_text("file", encoding="utf-8")
        arguments += ["--prompt", "inline", "--prompt-file", str(prompt_path)]
        expected = "not allowed with argument"
    elif case == "missing":
        arguments += ["--prompt-file", str(prompt_path)]
        expected = "cannot read --prompt-file"
    else:
        prompt_path.write_bytes(b"\xff")
        arguments += ["--prompt-file", str(prompt_path)]
        expected = "cannot read --prompt-file"

    result = subprocess.run(arguments, capture_output=True, text=True, timeout=30)

    assert result.returncode == 2
    assert expected in result.stderr


def test_generate_cli_uses_dedicated_sampling_generator(tmp_path, monkeypatch) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    captured = {}

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            generator = options["generator"]
            captured["seed"] = generator.initial_seed()
            captured["draw"] = torch.rand((), generator=generator).item()
            return idx

    def load_model(checkpoint_path, device):
        torch.rand(10)  # Model loading must not consume the sampling stream.
        return Model(), {"step": 0, "val_loss": 0.0}

    monkeypatch.setitem(generate_cli["main"].__globals__, "load_model", load_model)
    monkeypatch.setattr(
        sys, "argv",
        ["generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
         "--tokenizer", str(tokenizer_path), "--device", "cpu", "--seed", "42"],
    )
    generate_cli["main"]()

    assert captured["seed"] == 42
    assert captured["draw"] == torch.rand((), generator=torch.Generator().manual_seed(42)).item()


def test_generate_cli_requests_greedy_decoding(tmp_path, monkeypatch) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    captured = {}

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            captured.update(options)
            return idx

    monkeypatch.setitem(
        generate_cli["main"].__globals__,
        "load_model",
        lambda checkpoint_path, device: (Model(), {"step": 0, "val_loss": 0.0}),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
            "--tokenizer", str(tokenizer_path), "--device", "cpu", "--greedy",
            "--min-p", "0.2", "--frequency-penalty", "0.3",
            "--presence-penalty", "0.4", "--typical-p", "0.6",
        ],
    )
    generate_cli["main"]()

    assert captured["do_sample"] is False
    assert captured["min_p"] == 0.2
    assert captured["frequency_penalty"] == 0.3
    assert captured["presence_penalty"] == 0.4
    assert captured["typical_p"] == 0.6


def test_generate_cli_encodes_suppressed_text_with_prompt_policy(tmp_path, monkeypatch) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    captured = {}

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            captured.update(options)
            return idx

    monkeypatch.setitem(
        generate_cli["main"].__globals__,
        "load_model",
        lambda checkpoint_path, device: (Model(), {"step": 0, "val_loss": 0.0}),
    )
    monkeypatch.setattr(
        sys, "argv",
        [
            "generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
            "--tokenizer", str(tokenizer_path), "--device", "cpu",
            "--allowed-special", "<|endoftext|>",
            "--suppress-text", "ab", "--suppress-text", "<|endoftext|>",
        ],
    )
    generate_cli["main"]()

    assert captured["suppress_sequences"] == [
        tokenizer.encode("ab"),
        [tokenizer.special_tokens["<|endoftext|>"]],
    ]


def test_generate_cli_ranks_best_of_candidates_and_keeps_outputs_aligned(
    tmp_path, monkeypatch, capsys
) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    prompt_ids = tokenizer.encode("P")

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            assert idx.size(0) == 3
            assert options["return_logprobs"] is True
            rows = [
                prompt_ids + tokenizer.encode("a!z"),
                prompt_ids + tokenizer.encode("bcd"),
                prompt_ids + tokenizer.encode("def"),
            ]
            return torch.tensor(rows), [
                [-0.1, -0.1, -100.0],
                [-0.2, -0.2, -0.2],
                [-0.2, -0.2, -0.2],
            ]

    monkeypatch.setitem(
        generate_cli["main"].__globals__,
        "load_model",
        lambda checkpoint_path, device: (Model(), {"step": 0, "val_loss": 0.0}),
    )
    monkeypatch.setattr(
        sys, "argv",
        [
            "generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
            "--tokenizer", str(tokenizer_path), "--device", "cpu", "--prompt", "P",
            "--stop", "!", "--best-of", "3", "--num-samples", "2", "--json",
            "--include-token-ids", "--include-logprobs", "--continuation-only",
        ],
    )

    generate_cli["main"]()
    result = json.loads(capsys.readouterr().out)

    assert result["completions"] == ["a!", "bcd"]
    assert result["token_ids"] == [tokenizer.encode("a!"), tokenizer.encode("bcd")]
    assert result["token_logprobs"] == [[-0.1, -0.1], [-0.2, -0.2, -0.2]]


def test_generate_cli_can_rank_best_of_by_mean_logprob(
    tmp_path, monkeypatch, capsys
) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    prompt_ids = tokenizer.encode("P")

    class Model:
        config = GPTConfig(vocab_size=tokenizer.vocab_size)

        def generate(self, idx, **options):
            rows = [
                prompt_ids + tokenizer.encode("a!z"),
                prompt_ids + tokenizer.encode("bcd"),
                prompt_ids + tokenizer.encode("efg"),
            ]
            return torch.tensor(rows), [
                [-0.25, -0.25, -100.0],
                [-0.2, -0.2, -0.2],
                [-0.2, -0.2, -0.2],
            ]

    monkeypatch.setitem(
        generate_cli["main"].__globals__,
        "load_model",
        lambda checkpoint_path, device: (Model(), {"step": 0, "val_loss": 0.0}),
    )
    monkeypatch.setattr(
        sys, "argv",
        [
            "generate.py", "--checkpoint", str(tmp_path / "unused.pt"),
            "--tokenizer", str(tokenizer_path), "--device", "cpu", "--prompt", "P",
            "--stop", "!", "--best-of", "3", "--num-samples", "2",
            "--best-of-score", "mean", "--json", "--continuation-only",
        ],
    )

    generate_cli["main"]()

    assert json.loads(capsys.readouterr().out)["completions"] == ["bcd", "efg"]


@pytest.mark.parametrize(
    "arguments,message",
    [
        (["--best-of", "1", "--num-samples", "2"], "at least --num-samples"),
        (["--best-of", "2", "--greedy"], "requires stochastic generation"),
        (["--best-of", "2", "--max-new-tokens", "0"], "at least one new token"),
        (["--best-of-score", "mean"], "requires --best-of"),
    ],
)
def test_generate_cli_rejects_invalid_best_of_before_loading(arguments, message) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
    result = subprocess.run(
        [sys.executable, str(script), "--checkpoint", "missing.pt", *arguments],
        capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 2
    assert message in result.stderr
    assert "No such file" not in result.stderr


def test_generate_cli_optional_eos_and_unknown_token(tmp_path: Path) -> None:
    tokenizer = ByteLevelBPETokenizer.train("", vocab_size=256)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    eos = tokenizer.special_tokens["<|endoftext|>"]
    config = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=8,
                       n_layer=1, n_head=1, n_embd=4, dropout=0.0)
    model = GPT(config)
    # A synthetic checkpoint that deterministically prefers EOS; not a trained model.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.ln_f.bias.fill_(1)
        model.token_emb.weight[eos].fill_(1)
        model.token_emb.weight[ord("x")].fill_(0.5)
    checkpoint_path = tmp_path / "synthetic.pt"
    torch.save({"model_config": config.to_dict(), "model_state": model.state_dict(),
                "step": 0, "val_loss": 0.0,
                "tokenizer_sha256": tokenizer_sha256(tokenizer_path)}, checkpoint_path)
    command = [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts/generate.py"),
               "--checkpoint", str(checkpoint_path), "--tokenizer", str(tokenizer_path),
               "--device", "cpu", "--prompt", "Hi", "--max-new-tokens", "3", "--top-k", "1"]

    def run(*extra):
        return subprocess.run(command + list(extra), capture_output=True, text=True, timeout=30)

    stopped = run("--eos-token", "<|endoftext|>", "--no-repeat-ngram-size", "2")
    assert stopped.returncode == 0, stopped.stderr
    assert stopped.stdout.splitlines()[-1] == "Hi<|endoftext|>"
    default = run()
    assert default.returncode == 0, default.stderr
    assert default.stdout.splitlines()[-1] == "Hi" + "<|endoftext|>" * 3
    suppressed = run("--suppress-special", "<|endoftext|>")
    assert suppressed.returncode == 0, suppressed.stderr
    assert suppressed.stdout.splitlines()[-1] == "Hixxx"
    suppressed_text = run(
        "--allowed-special", "<|endoftext|>", "--suppress-text", "<|endoftext|>"
    )
    assert suppressed_text.returncode == 0, suppressed_text.stderr
    assert suppressed_text.stdout.splitlines()[-1] == "Hixxx"
    special_prompt = run(
        "--prompt", "<|endoftext|>", "--allowed-special", "<|endoftext|>",
        "--no-repeat-ngram-size", "1", "--max-new-tokens", "1",
    )
    assert special_prompt.returncode == 0, special_prompt.stderr
    assert special_prompt.stdout.splitlines()[-1] == "<|endoftext|>x"
    ordinary_prompt = run(
        "--prompt", "<|endoftext|>", "--no-repeat-ngram-size", "1",
        "--max-new-tokens", "1",
    )
    assert ordinary_prompt.returncode == 0, ordinary_prompt.stderr
    assert ordinary_prompt.stdout.splitlines()[-1] == "<|endoftext|><|endoftext|>"
    minimum = run("--eos-token", "<|endoftext|>", "--min-new-tokens", "2")
    assert minimum.returncode == 0, minimum.stderr
    assert minimum.stdout.splitlines()[-1] == "Hixx<|endoftext|>"
    stopped_text = run(
        "--suppress-special", "<|endoftext|>", "--stop", "xx",
    )
    assert stopped_text.returncode == 0, stopped_text.stderr
    assert stopped_text.stdout.splitlines()[-1] == "Hixx"
    continuation = run(
        "--continuation-only", "--eos-token", "<|endoftext|>",
    )
    assert continuation.returncode == 0, continuation.stderr
    assert continuation.stdout.splitlines()[-1] == "<|endoftext|>"
    continuation_text_stop = run(
        "--continuation-only", "--suppress-special", "<|endoftext|>", "--stop", "xx",
    )
    assert continuation_text_stop.returncode == 0, continuation_text_stop.stderr
    assert continuation_text_stop.stdout.splitlines()[-1] == "xx"
    batched = run("--num-samples", "3")
    assert batched.returncode == 0, batched.stderr
    assert batched.stdout.count("--- sample ") == 3
    assert batched.stdout.count("Hi" + "<|endoftext|>" * 3) == 3
    best_of = run("--best-of", "3", "--num-samples", "2")
    assert best_of.returncode == 0, best_of.stderr
    assert best_of.stdout.count("--- sample ") == 2
    json_prompt = "Hé\n"
    json_single = run("--json", "--prompt", json_prompt, "--max-new-tokens", "0")
    assert json_single.returncode == 0, json_single.stderr
    assert json.loads(json_single.stdout) == {
        "step": 0,
        "val_loss": 0.0,
        "completions": [json_prompt],
    }
    assert "loaded checkpoint" not in json_single.stdout
    assert "--- sample" not in json_single.stdout
    json_batched = run(
        "--json", "--prompt", json_prompt, "--max-new-tokens", "0", "--num-samples", "2",
    )
    assert json_batched.returncode == 0, json_batched.stderr
    assert json.loads(json_batched.stdout)["completions"] == [json_prompt, json_prompt]
    assert "--- sample" not in json_batched.stdout
    json_tokens = run(
        "--json", "--include-token-ids", "--prompt", json_prompt,
        "--max-new-tokens", "0", "--num-samples", "2",
    )
    assert json_tokens.returncode == 0, json_tokens.stderr
    assert json.loads(json_tokens.stdout)["token_ids"] == [
        tokenizer.encode(json_prompt), tokenizer.encode(json_prompt),
    ]
    json_continuations = run(
        "--json", "--continuation-only", "--prompt", "Hi",
        "--eos-token", "<|endoftext|>", "--num-samples", "2",
    )
    assert json_continuations.returncode == 0, json_continuations.stderr
    assert json.loads(json_continuations.stdout)["completions"] == [
        "<|endoftext|>", "<|endoftext|>",
    ]
    json_continuation_tokens = run(
        "--json", "--include-token-ids", "--continuation-only", "--prompt", "Hi",
        "--eos-token", "<|endoftext|>", "--num-samples", "2",
    )
    assert json.loads(json_continuation_tokens.stdout)["token_ids"] == [[eos], [eos]]
    json_logprobs = run(
        "--json", "--include-token-ids", "--include-logprobs", "--prompt", "Hi",
        "--eos-token", "<|endoftext|>", "--num-samples", "2", "--top-k", "1",
    )
    logprob_result = json.loads(json_logprobs.stdout)
    assert logprob_result["token_ids"] == [
        tokenizer.encode("Hi") + [eos], tokenizer.encode("Hi") + [eos],
    ]
    assert logprob_result["token_logprobs"] == [
        [None, None, 0.0], [None, None, 0.0],
    ]
    continuation_logprobs = run(
        "--json", "--include-token-ids", "--include-logprobs", "--continuation-only",
        "--prompt", "Hi", "--eos-token", "<|endoftext|>", "--top-k", "1",
    )
    assert json.loads(continuation_logprobs.stdout)["token_logprobs"] == [[0.0]]
    empty_continuation = run(
        "--json", "--include-token-ids", "--continuation-only", "--prompt", "Hi",
        "--max-new-tokens", "0",
    )
    assert empty_continuation.returncode == 0, empty_continuation.stderr
    assert json.loads(empty_continuation.stdout)["completions"] == [""]
    assert json.loads(empty_continuation.stdout)["token_ids"] == [[]]
    empty_logprobs = run(
        "--json", "--include-token-ids", "--include-logprobs", "--continuation-only",
        "--prompt", "Hi", "--max-new-tokens", "0",
    )
    assert json.loads(empty_logprobs.stdout)["token_logprobs"] == [[]]
    unknown = run("--eos-token", "<missing>")
    assert unknown.returncode == 2
    assert "unknown special token" in unknown.stderr
    invalid = run("--temperature", "0")
    assert invalid.returncode == 2
    assert "temperature must be finite and positive" in invalid.stderr
    invalid_min_p = run("--min-p", "0")
    assert invalid_min_p.returncode == 2
    assert "min_p must be finite and in (0, 1]" in invalid_min_p.stderr
    typical = run("--typical-p", "0.5", "--top-k", "1")
    assert typical.returncode == 0, typical.stderr
    biased = run(
        "--json", "--include-token-ids", "--continuation-only", "--prompt", "Hi",
        "--max-new-tokens", "1", "--logit-bias", "0=1000", "--greedy",
    )
    assert biased.returncode == 0, biased.stderr
    assert json.loads(biased.stdout)["token_ids"] == [[0]]
    invalid_typical_p = run("--typical-p", "0")
    assert invalid_typical_p.returncode == 2
    assert "typical_p must be finite and in (0, 1]" in invalid_typical_p.stderr
    invalid_penalty = run("--repetition-penalty", "0.5")
    assert invalid_penalty.returncode == 2
    assert "repetition_penalty must be finite and at least 1" in invalid_penalty.stderr
    invalid_frequency = run("--frequency-penalty", "-0.5")
    assert invalid_frequency.returncode == 2
    assert "frequency_penalty must be finite and nonnegative" in invalid_frequency.stderr
    invalid_samples = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--num-samples", "0"], capture_output=True, text=True, timeout=30,
    )
    assert invalid_samples.returncode == 2
    assert "must be a positive integer" in invalid_samples.stderr
    for values, message in [
        (["broken"], "TOKEN_ID=finite_bias"),
        (["1=inf"], "TOKEN_ID=finite_bias"),
        (["1=2", "1=3"], "duplicate --logit-bias token ID"),
    ]:
        invalid_bias = subprocess.run(
            [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
             *(part for value in values for part in ("--logit-bias", value))],
            capture_output=True, text=True, timeout=30,
        )
        assert invalid_bias.returncode == 2
        assert message in invalid_bias.stderr
    out_of_range_bias = run("--logit-bias", "257=1")
    assert out_of_range_bias.returncode == 2
    assert "model vocabulary token IDs" in out_of_range_bias.stderr
    token_ids_without_json = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--include-token-ids"], capture_output=True, text=True, timeout=30,
    )
    assert token_ids_without_json.returncode == 2
    assert "--include-token-ids requires --json" in token_ids_without_json.stderr
    logprobs_without_tokens = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--json", "--include-logprobs"], capture_output=True, text=True, timeout=30,
    )
    assert logprobs_without_tokens.returncode == 2
    assert "--include-logprobs requires --include-token-ids" in logprobs_without_tokens.stderr
    empty_stop = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--tokenizer", str(tokenizer_path), "--stop", ""],
        capture_output=True, text=True, timeout=30,
    )
    assert empty_stop.returncode == 2
    assert "must encode to at least one token" in empty_stop.stderr
    empty_suppression = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--tokenizer", str(tokenizer_path), "--suppress-text", ""],
        capture_output=True, text=True, timeout=30,
    )
    assert empty_suppression.returncode == 2
    assert "must encode to at least one token" in empty_suppression.stderr
    invalid_ngram = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--no-repeat-ngram-size", "0"], capture_output=True, text=True, timeout=30,
    )
    assert invalid_ngram.returncode == 2
    assert "must be a positive integer" in invalid_ngram.stderr
    unknown_prompt_token = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--tokenizer", str(tokenizer_path), "--allowed-special", "<missing>"],
        capture_output=True, text=True, timeout=30,
    )
    assert unknown_prompt_token.returncode == 2
    assert "unknown special token" in unknown_prompt_token.stderr
    unknown_suppressed = subprocess.run(
        [sys.executable, command[1], "--checkpoint", str(tmp_path / "missing.pt"),
         "--tokenizer", str(tokenizer_path), "--suppress-special", "<missing>"],
        capture_output=True, text=True, timeout=30,
    )
    assert unknown_suppressed.returncode == 2
    assert "unknown special token" in unknown_suppressed.stderr
    mismatched_tokenizer = ByteLevelBPETokenizer.train("aaaa", vocab_size=258)
    mismatched_path = tmp_path / "mismatched-tokenizer.json"
    mismatched_tokenizer.save(mismatched_path)
    mismatch = run("--tokenizer", str(mismatched_path))
    assert mismatch.returncode == 2
    assert "tokenizer vocabulary size 258" in mismatch.stderr
    assert "checkpoint vocabulary size 257" in mismatch.stderr
    same_size_tokenizer = ByteLevelBPETokenizer.train(
        "", vocab_size=256, special_tokens=("<different>",)
    )
    same_size_path = tmp_path / "same-size-tokenizer.json"
    same_size_tokenizer.save(same_size_path)
    fingerprint_mismatch = run("--tokenizer", str(same_size_path))
    assert fingerprint_mismatch.returncode == 2
    assert "does not match checkpoint fingerprint" in fingerprint_mismatch.stderr

    legacy_checkpoint = tmp_path / "legacy.pt"
    torch.save({"model_config": config.to_dict(), "model_state": model.state_dict(),
                "step": 0, "val_loss": 0.0}, legacy_checkpoint)
    legacy_command = command.copy()
    legacy_command[legacy_command.index(str(checkpoint_path))] = str(legacy_checkpoint)
    legacy = subprocess.run(
        legacy_command + ["--tokenizer", str(same_size_path)],
        capture_output=True, text=True, timeout=30,
    )
    assert legacy.returncode == 0, legacy.stderr
    missing_eos = run("--min-new-tokens", "1")
    assert missing_eos.returncode == 2
    assert "requires --eos-token" in missing_eos.stderr
    excessive_minimum = run(
        "--eos-token", "<|endoftext|>", "--max-new-tokens", "1",
        "--min-new-tokens", "2",
    )
    assert excessive_minimum.returncode == 2
    assert "must not exceed" in excessive_minimum.stderr
