import torch

def grpo_loss(
    logp: torch.Tensor,             # [B, L]  log π_θ, has grad
    old_logp: torch.Tensor,         # [B, L]  log π_old, no grad
    ref_logp: torch.Tensor,         # [B, L]  log π_ref, no grad
    advantages: torch.Tensor,       # [B]     from group_advantages
    completion_mask: torch.Tensor,  # [B, L]  1 = real token, 0 = pad after EOS
    epsilon: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:                  # scalar loss

    batch_size = logp.shape[0]
    ratio = torch.exp((logp - old_logp)* completion_mask)                           # [B, L]
    clipped_ratio = torch.clip(ratio, 1.0-epsilon, 1.0 + epsilon)                   # [B, L]
    advantage_broadcast = advantages.unsqueeze(-1)                                  # [B, 1]
    ratio_advantage = ratio * advantage_broadcast                                   # [B, L]  
    clipped_ratio_advantage = clipped_ratio * advantage_broadcast                   # [B, L]
    min_ratio_advantage = torch.minimum(ratio_advantage, clipped_ratio_advantage)   # [B, L]
    num_tokens_per_answer = completion_mask.sum(dim=-1, keepdim=True)               # [B, 1]
    x = (ref_logp - logp) * completion_mask                                         # [B, L]
    kl = (torch.exp((x)) - (x) - 1.0)                                               # [B, L]
    ratio_kl = min_ratio_advantage - beta*kl                                        # [B, L]
    masked_ratio_kl = ratio_kl * completion_mask                                    # [B, L]
    loss = masked_ratio_kl.sum(dim=-1, keepdim=True)                                # [B, 1]
    loss /= num_tokens_per_answer                                                   # [B, 1]
    loss = torch.sum(loss)                                                          # []
    loss /= -1.0 * batch_size

    return loss





