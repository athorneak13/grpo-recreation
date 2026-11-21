import torch

def group_advantages(
        rewards: torch.Tensor,      # [B], B = num_questions x G
        G: int, 
        eps: float = 1e-8
) -> torch.Tensor:                  # [B], one Â per completion


    assert rewards.shape[0] % G == 0
    grouped = rewards.float().view(-1, G)                                       # [num_questions, G]
    group_means = grouped.mean(dim=-1, keepdim=True)                    # [num_questions, 1]  
    group_stds = grouped.std(dim=-1, keepdim=True, correction=0)        # [num_questions, 1]

    norm = (grouped - group_means)/(group_stds + eps)       # [num_questions, G]
    advantages = norm.view(-1)                              # [num_questions x G, ]

    return advantages
