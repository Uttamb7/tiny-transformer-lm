from __future__ import annotations

import math
from collections.abc import Collection, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tinylm.model.attention import CausalSelfAttention, KVCache
from tinylm.model.config import GPTConfig


class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config: GPTConfig, use_fused_attn: bool = False) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config, use_fused=use_fused_attn)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_cached(
        self, x: torch.Tensor, cache: KVCache | None = None
    ) -> tuple[torch.Tensor, KVCache]:
        attended, cache = self.attn.forward_cached(self.ln_1(x), cache)
        x = x + attended
        x = x + self.mlp(self.ln_2(x))
        return x, cache


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, use_fused_attn: bool = False) -> None:
        super().__init__()
        self.config = config
        self.use_fused_attn = use_fused_attn
        self.gradient_checkpointing = False

        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [Block(config, use_fused_attn=use_fused_attn) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying: input embedding and output projection share weights
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # scaled init for residual projections, per GPT-2
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.config.block_size}")

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.token_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=-1, label_smoothing=label_smoothing,
            )
            return logits, loss
        else:
            logits = self.lm_head(x[:, [-1], :])
            return logits, None

    def _forward_cached(
        self, idx: torch.Tensor, cache: list[KVCache] | None = None
    ) -> tuple[torch.Tensor, list[KVCache]]:
        past_length = cache[0][0].size(2) if cache else 0
        if past_length + idx.size(1) > self.config.block_size:
            raise ValueError("cached sequence exceeds block_size")
        pos = torch.arange(
            past_length, past_length + idx.size(1), dtype=torch.long, device=idx.device
        )
        x = self.drop(self.token_emb(idx) + self.pos_emb(pos))
        next_cache = []
        for layer, block in enumerate(self.blocks):
            assert isinstance(block, Block)
            x, layer_cache = block.forward_cached(x, cache[layer] if cache else None)
            next_cache.append(layer_cache)
        return self.lm_head(self.ln_f(x)[:, [-1], :]), next_cache

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        min_p: float | None = None,
        typical_p: float | None = None,
        eos_token_id: int | None = None,
        min_new_tokens: int = 0,
        logit_bias: Mapping[int, float] | None = None,
        repetition_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        no_repeat_ngram_size: int | None = None,
        suppress_token_ids: Collection[int] | None = None,
        suppress_sequences: Collection[Collection[int]] | None = None,
        stop_sequences: Collection[Collection[int]] | None = None,
        use_cache: bool = True,
        generator: torch.Generator | None = None,
        do_sample: bool = True,
        return_logprobs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[list[float]]]:
        """Append tokens, optionally stopping each row at a newly generated EOS.

        Finished rows retain EOS and are padded with it until every row finishes
        or the token budget is exhausted. EOS tokens in the prompt are ignored.
        """
        if idx.ndim != 2 or idx.size(0) < 1 or idx.size(1) < 1:
            raise ValueError("idx must be a non-empty 2D prompt tensor")
        if idx.dtype not in (torch.int32, torch.int64):
            raise ValueError("idx must contain integer token IDs")
        if ((idx < 0) | (idx >= self.config.vocab_size)).any().item():
            raise ValueError("idx token IDs must be within the model vocabulary")
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer")
        if top_p is not None and (
            not isinstance(top_p, (int, float))
            or isinstance(top_p, bool)
            or not math.isfinite(top_p)
            or not 0 < top_p <= 1
        ):
            raise ValueError("top_p must be finite and in (0, 1]")
        if min_p is not None and (
            not isinstance(min_p, (int, float))
            or isinstance(min_p, bool)
            or not math.isfinite(min_p)
            or not 0 < min_p <= 1
        ):
            raise ValueError("min_p must be finite and in (0, 1]")
        if typical_p is not None and (
            not isinstance(typical_p, (int, float))
            or isinstance(typical_p, bool)
            or not math.isfinite(typical_p)
            or not 0 < typical_p <= 1
        ):
            raise ValueError("typical_p must be finite and in (0, 1]")
        if logit_bias is None:
            biases: dict[int, float] = {}
        elif not isinstance(logit_bias, Mapping) or any(
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or not 0 <= token_id < self.config.vocab_size
            or not isinstance(bias, (int, float))
            or isinstance(bias, bool)
            or not math.isfinite(bias)
            for token_id, bias in logit_bias.items()
        ):
            raise ValueError(
                "logit_bias must map model vocabulary token IDs to finite numbers"
            )
        else:
            biases = dict(logit_bias)
        if (
            not isinstance(repetition_penalty, (int, float))
            or isinstance(repetition_penalty, bool)
            or not math.isfinite(repetition_penalty)
            or repetition_penalty < 1
        ):
            raise ValueError("repetition_penalty must be finite and at least 1")
        for name, penalty in (
            ("frequency_penalty", frequency_penalty),
            ("presence_penalty", presence_penalty),
        ):
            if (
                not isinstance(penalty, (int, float))
                or isinstance(penalty, bool)
                or not math.isfinite(penalty)
                or penalty < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if no_repeat_ngram_size is not None and (
            not isinstance(no_repeat_ngram_size, int)
            or isinstance(no_repeat_ngram_size, bool)
            or no_repeat_ngram_size < 1
        ):
            raise ValueError("no_repeat_ngram_size must be a positive integer")
        if suppress_token_ids is None:
            suppressed: set[int] = set()
        elif isinstance(suppress_token_ids, (str, bytes)) or not isinstance(
            suppress_token_ids, Collection
        ):
            raise ValueError("suppress_token_ids must be a collection of vocabulary token IDs")
        else:
            suppressed = set(suppress_token_ids)
            if any(
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or not 0 <= token_id < self.config.vocab_size
                for token_id in suppressed
            ):
                raise ValueError("suppress_token_ids must contain only model vocabulary token IDs")
        def validate_sequences(
            sequences: Collection[Collection[int]] | None, name: str
        ) -> list[tuple[int, ...]]:
            if sequences is None:
                return []
            if isinstance(sequences, (str, bytes)) or not isinstance(sequences, Collection):
                raise ValueError(f"{name} must be a collection of token sequences")
            validated = []
            for sequence in sequences:
                if (
                    isinstance(sequence, (str, bytes))
                    or not isinstance(sequence, Collection)
                    or not sequence
                    or any(
                        not isinstance(token_id, int)
                        or isinstance(token_id, bool)
                        or not 0 <= token_id < self.config.vocab_size
                        for token_id in sequence
                    )
                ):
                    raise ValueError(
                        f"{name} must contain non-empty model vocabulary token sequences"
                    )
                validated.append(tuple(sequence))
            return validated

        blocked = validate_sequences(suppress_sequences, "suppress_sequences")
        stops = validate_sequences(stop_sequences, "stop_sequences")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        if not isinstance(return_logprobs, bool):
            raise ValueError("return_logprobs must be a boolean")
        if eos_token_id is not None and (
            not isinstance(eos_token_id, int)
            or isinstance(eos_token_id, bool)
            or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id must be an integer within the model vocabulary")
        if (
            not isinstance(min_new_tokens, int)
            or isinstance(min_new_tokens, bool)
            or min_new_tokens < 0
        ):
            raise ValueError("min_new_tokens must be a nonnegative integer")
        if min_new_tokens > max_new_tokens:
            raise ValueError("min_new_tokens must not exceed max_new_tokens")
        if min_new_tokens and eos_token_id is None:
            raise ValueError("min_new_tokens requires eos_token_id")
        if eos_token_id is not None:
            stops.append((eos_token_id,))
        self.eval()
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        padding_ids = torch.zeros(idx.size(0), dtype=torch.long, device=idx.device)
        token_logprobs: list[list[float]] = [[] for _ in range(idx.size(0))]
        cache: list[KVCache] | None = None
        for generated in range(max_new_tokens):
            if use_cache and cache is not None and cache[0][0].size(2) < self.config.block_size:
                logits, cache = self._forward_cached(idx[:, -1:], cache)
            else:
                idx_cond = idx[:, -self.config.block_size :]
                if use_cache:
                    logits, cache = self._forward_cached(idx_cond)
                else:
                    logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            for token_id, bias in biases.items():
                logits[:, token_id] += bias
            logits /= temperature

            if repetition_penalty != 1:
                repeated = torch.gather(logits, 1, idx)
                repeated = torch.where(
                    repeated < 0,
                    repeated * repetition_penalty,
                    repeated / repetition_penalty,
                )
                logits.scatter_(1, idx, repeated)

            if frequency_penalty or presence_penalty:
                counts = torch.zeros_like(logits)
                counts.scatter_add_(1, idx, torch.ones_like(idx, dtype=logits.dtype))
                logits -= frequency_penalty * counts
                logits -= presence_penalty * (counts > 0)

            if suppressed:
                logits[:, list(suppressed)] = float("-inf")

            if blocked:
                for row in range(idx.size(0)):
                    if finished[row].item():
                        continue
                    tokens = idx[row].tolist()
                    for sequence in blocked:
                        blocked_prefix = sequence[:-1]
                        if not blocked_prefix or tokens[-len(blocked_prefix):] == list(
                            blocked_prefix
                        ):
                            logits[row, sequence[-1]] = float("-inf")

            if no_repeat_ngram_size is not None:
                size = no_repeat_ngram_size
                for row in range(idx.size(0)):
                    if finished[row].item() or idx.size(1) + 1 < size:
                        continue
                    tokens = idx[row].tolist()
                    prefix = tokens[-(size - 1) :] if size > 1 else []
                    banned = {
                        tokens[start + size - 1]
                        for start in range(len(tokens) - size + 1)
                        if tokens[start : start + size - 1] == prefix
                    }
                    logits[row, list(banned)] = float("-inf")

            if eos_token_id is not None and generated < min_new_tokens:
                logits[:, eos_token_id] = float("-inf")

            logits[finished] = 0
            exhausted = ~torch.isfinite(logits).any(dim=1) & ~finished
            if exhausted.any():
                raise ValueError("generation constraints banned every token")

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if min_p is not None:
                logits[logits < logits.max(dim=-1, keepdim=True).values + math.log(min_p)] = (
                    float("-inf")
                )

            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(probs, dim=-1)
                sorted_mask = cum_probs - probs > top_p
                sorted_logits[sorted_mask] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter(
                    1, sorted_idx, sorted_logits
                )

            if typical_p is not None:
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                entropy = -torch.where(
                    torch.isfinite(log_probs), log_probs * probs, 0
                ).sum(dim=-1, keepdim=True)
                shifted = (-log_probs - entropy).abs()
                _, sorted_idx = torch.sort(shifted)
                sorted_logits = torch.gather(logits, 1, sorted_idx)
                sorted_probs = torch.gather(probs, 1, sorted_idx)
                sorted_logits[torch.cumsum(sorted_probs, dim=-1) - sorted_probs > typical_p] = (
                    float("-inf")
                )
                logits = torch.full_like(logits, float("-inf")).scatter(
                    1, sorted_idx, sorted_logits
                )

            probs = F.softmax(logits, dim=-1)
            if do_sample:
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            else:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            if return_logprobs:
                selected = F.log_softmax(logits, dim=-1).gather(1, next_id)[:, 0]
                for row, value in enumerate(selected.tolist()):
                    if not finished[row].item():
                        token_logprobs[row].append(value)
            if stops:
                next_id = torch.where(finished[:, None], padding_ids[:, None], next_id)
            idx = torch.cat((idx, next_id), dim=1)
            if stops:
                newly_finished = torch.zeros_like(finished)
                for sequence in stops:
                    if len(sequence) <= generated + 1:
                        expected = torch.tensor(sequence, dtype=torch.long, device=idx.device)
                        newly_finished |= (idx[:, -len(sequence):] == expected).all(dim=1)
                newly_finished &= ~finished
                padding_ids[newly_finished] = next_id[newly_finished, 0]
                finished |= newly_finished
            if stops and finished.all():
                break
        return (idx, token_logprobs) if return_logprobs else idx
