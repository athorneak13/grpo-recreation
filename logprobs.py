import torch
import torch.nn.functional as F
from transformers import PreTrainedModel


def get_per_token_logprobs(
        model: PreTrainedModel,
        input_ids: torch.Tensor,        # [B, T]
        attention_mask: torch.Tensor,   # [B, T]
        completion_len: int,            
) -> torch.Tensor:                      # [B, completion_len]

    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state   # [B, T, H]
    hidden = hidden[:, -completion_len-1:-1, :]                                                  # [B, L, H]
    logits = model.lm_head(hidden)                                                               # [B, L, V]
    logprobs = F.log_softmax(logits.float(), dim=-1)                                             # [B, L, V]
    targets = input_ids[:, -completion_len:]                                                     # [B, L]
    token_logprobs = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)                      # [B, L]

    return token_logprobs