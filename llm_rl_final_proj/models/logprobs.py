from __future__ import annotations

import torch
import torch.nn.functional as F

from llm_rl_final_proj.models.load import PolicyModel


def compute_per_token_logprobs(
    model: PolicyModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    enable_grad: bool = True,
) -> torch.Tensor:
    """Returns log p(x_t | x_<t) for t in [1, L-1]. Shape: [B, L-1]."""
    with torch.set_grad_enabled(enable_grad):
        # TODO(student): run the causal LM, align logits with the next-token targets,
        # and return per-token log-probabilities of the observed tokens.
        # Hint: use F.cross_entropy with reduction='none' for memory efficiency.
        # Notation: - from HW4
        # B = batch size (number of sequences)
        # L = tokenized sequence length including prompt, completion, and any padding
        # V = vocabulary size
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = out.logits  #[B,L,V]
        B, L_minus_1, V = logits[:, :-1, :].shape
        logits_flat = logits[:, :-1, :].reshape(B * L_minus_1, V) #[B*(L-1), V]
        targets_flat = input_ids[:, 1:].reshape(B * L_minus_1) #[B*(L-1)]
        nll = F.cross_entropy(logits_flat, targets_flat, reduction="none")
        return -nll.reshape(B, L_minus_1)


def build_completion_mask(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_input_len: int,
    pad_token_id: int,
) -> torch.Tensor:
    """Mask over per-token positions [B, L-1], selecting completion tokens only."""
    del pad_token_id
    # TODO(student): build a float mask of shape [B, L-1] that selects only completion tokens.
    # Be careful about the one-token shift between logits[:, :-1] and input_ids[:, 1:].
    # input_ids. Here input_ids and attention_mask both have shape [B, L].- from HW4
    B, L = input_ids.shape
    token_indices = torch.arange(1, L, device=input_ids.device).unsqueeze(0)  #[1,L-1]
    #log prob index t --> scores at input position t+1
    completion_mask = (token_indices >= prompt_input_len).float()
    #no padding using attention_mask[:, 1:]
    completion_mask = completion_mask * attention_mask[:, 1:].float()
    return completion_mask


def masked_sum(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum() / (mask.sum() + eps)


def masked_mean_per_row(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (x * mask).sum(dim=1) / (mask.sum(dim=1) + eps)


def approx_kl_from_logprobs(
    new_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
    log_ratio_clip: float = 20.0,
) -> torch.Tensor:
    """Positive KL proxy from sampled actions.

    Uses estimator: exp(delta) - delta - 1 where delta = log p_ref(a) - log p_new(a).
    """
    # TODO(student): implement the sampled-token KL proxy used throughout the codebase.
    # You should mask out non-completion positions and return a scalar batch mean.
    delta = torch.clamp(ref_logprobs - new_logprobs, -log_ratio_clip, log_ratio_clip)
    per_token = torch.exp(delta) - delta - 1
    return masked_mean(per_token, mask, eps=eps)
