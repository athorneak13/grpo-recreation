"""Batched sampling of G completions per prompt.

Layout of a Rollout (N = num_prompts * G rows, group of row r is r // G):

    sequence_ids   (N, P + L)   [left-padded prompt | completion (right-padded)]
    attention_mask (N, P + L)   1 on real prompt tokens and on completion tokens up to & incl. first EOS
    position_ids   (N, P + L)   cumsum(attention_mask) - 1, clamped at 0 (correct positions under left padding)
    completion_ids (N, L)       = sequence_ids[:, P:]
    completion_mask(N, L)       1 up to and including the first EOS, 0 after (and 0 for nothing else)

To get per-token log-probs of the completion from a forward pass on sequence_ids:
    logits = model(sequence_ids, attention_mask=..., position_ids=...).logits
    logits for completion token t live at position P + t - 1, i.e. logits[:, P-1:-1]

Note: Qwen's pad token (<|endoftext|>) is also one of its EOS ids, so the completion mask is
built from the *first* EOS position, never from `ids != pad_token_id`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Rollout:
    sequence_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    completion_ids: torch.Tensor
    completion_mask: torch.Tensor
    prompt_len: int  # P
    group_size: int  # G
    completion_texts: list[str]
    truncated: torch.Tensor  # (N,) bool — no EOS within max_new_tokens

    @property
    def num_groups(self) -> int:
        return self.sequence_ids.shape[0] // self.group_size

    @property
    def completion_lengths(self) -> torch.Tensor:
        return self.completion_mask.sum(-1)

    def to(self, device) -> "Rollout":
        for name in ("sequence_ids", "attention_mask", "position_ids", "completion_ids", "completion_mask", "truncated"):
            setattr(self, name, getattr(self, name).to(device))
        return self


def eos_token_ids(model, tokenizer) -> list[int]:
    ids = model.generation_config.eos_token_id
    if ids is None:
        ids = tokenizer.eos_token_id
    ids = [ids] if isinstance(ids, int) else list(ids)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids


def completion_mask_from_ids(completion_ids: torch.Tensor, eos_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask = 1 for tokens up to and including the first EOS. Returns (mask, truncated)."""
    is_eos = torch.isin(completion_ids, torch.tensor(eos_ids, device=completion_ids.device))
    # number of EOS tokens strictly before position t
    eos_before = torch.cumsum(is_eos.int(), dim=-1) - is_eos.int()
    mask = (eos_before == 0).long()
    truncated = ~is_eos.any(dim=-1)
    return mask, truncated


def position_ids_from_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    return (attention_mask.long().cumsum(-1) - 1).clamp(min=0)


@torch.no_grad()
def generate_rollouts(
    model,
    tokenizer,
    prompts: list[str],
    group_size: int,
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    do_sample: bool = True,
    gen_batch_size: int | None = None,
) -> Rollout:
    """Sample `group_size` completions per prompt from the model's *unmodified* distribution.

    top_k / top_p / repetition_penalty are explicitly disabled so the samples come from
    pi_old exactly (Qwen's generation_config defaults would otherwise truncate the distribution,
    which makes the ratio and KL inconsistent with how the tokens were actually drawn).
    """
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    prompt_ids = enc.input_ids.repeat_interleave(group_size, dim=0).to(device)
    prompt_mask = enc.attention_mask.repeat_interleave(group_size, dim=0).to(device)
    P = prompt_ids.shape[1]
    eos_ids = eos_token_ids(model, tokenizer)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_ids,
        top_k=0 if do_sample else None,
        top_p=1.0 if do_sample else None,
        temperature=temperature if do_sample else None,
        repetition_penalty=1.0,
        use_cache=True,
    )

    was_training = model.training
    model.eval()
    try:
        N = prompt_ids.shape[0]
        bs = gen_batch_size or N
        chunks = []
        for s in range(0, N, bs):
            out = model.generate(input_ids=prompt_ids[s : s + bs], attention_mask=prompt_mask[s : s + bs], **gen_kwargs)
            chunks.append(out[:, P:])
    finally:
        model.train(was_training)

    L = max(c.shape[1] for c in chunks)
    completion_ids = torch.full((prompt_ids.shape[0], L), tokenizer.pad_token_id, dtype=prompt_ids.dtype, device=device)
    row = 0
    for c in chunks:
        completion_ids[row : row + c.shape[0], : c.shape[1]] = c
        row += c.shape[0]

    completion_mask, truncated = completion_mask_from_ids(completion_ids, eos_ids)
    attention_mask = torch.cat([prompt_mask.long(), completion_mask], dim=1)
    sequence_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    texts = tokenizer.batch_decode(
        [ids[m.bool()] for ids, m in zip(completion_ids, completion_mask)], skip_special_tokens=True
    )
    return Rollout(
        sequence_ids=sequence_ids,
        attention_mask=attention_mask,
        position_ids=position_ids_from_mask(attention_mask),
        completion_ids=completion_ids,
        completion_mask=completion_mask,
        prompt_len=P,
        group_size=group_size,
        completion_texts=texts,
        truncated=truncated,
    )
