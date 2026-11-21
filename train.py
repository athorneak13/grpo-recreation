import torch
from loss import grpo_loss
from advantages import group_advantages
from data import load_gsm8k, batches
from transformers import AutoModelForCausalLM, AutoTokenizer
from data import build_prompt
from rollout import generate_rollouts
from reward import rewards, extract_answer
from logprobs import get_per_token_logprobs
from dataclasses import dataclass, asdict
from utils import rollout_metrics, Logger, setup_memory, save_checkpoint, set_seed








@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    questions_per_step: int = 32
    G: int = 8
    mu: int = 1
    beta: float = 0.04
    epsilon: float = 0.2
    lr: float = 1e-6
    max_new_tokens: int = 512
    temperature: float = 1.0
    micro_batch_size: int = 16      # rows per logprob forward (memory)
    num_steps: int = 200
    seed: int = 0
    run_dir: str = "runs/default"
    save_every: int = 50
    use_wandb: bool = False



def train_step(policy, ref_model, optimizer, tokenizer, batch, cfg: TrainConfig) -> dict:
    # sample G outputs (cfg.G) for each question in Db
    
    prompts = [build_prompt(tokenizer, ex.question) for ex in batch]
    rollout = generate_rollouts(policy, tokenizer, prompts, group_size=cfg.G,
                            max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature)
    
    format_hits = torch.tensor([extract_answer(t) is not None for t in rollout.completion_texts])
    # Compute rewards from each output for each question
    answers = [ex.answer for ex in batch for _ in range(cfg.G)] # [a0]*G + [a1]*G + ...
    r = torch.tensor(rewards(rollout.completion_texts, answers), device=rollout.sequence_ids.device)  # [Batch*G], each 1.0 or 0.0
    metrics = rollout_metrics(r, rollout.completion_mask, cfg.G, truncated=rollout.truncated, format_hits=format_hits)
    # Compute Â_i_t for each output for each question
    advantages = group_advantages(r, cfg.G) # [Batch*Group,]
    N = rollout.sequence_ids.shape[0] # batch * groups
    L = rollout.completion_ids.shape[1]
    ref_logprobs_chunks = []
    old_logprobs_chunks = []
    with torch.no_grad():
        for s in range(0, N, cfg.micro_batch_size):
            rows = slice(s, s+cfg.micro_batch_size)
            ids = rollout.sequence_ids[rows]
            mask = rollout.attention_mask[rows]
            ref_logprobs_chunks.append(get_per_token_logprobs(ref_model, ids, mask, L))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                old_logprob_chunk = get_per_token_logprobs(policy, ids, mask, L)
            old_logprobs_chunks.append(old_logprob_chunk)
        ref_logp = torch.cat(ref_logprobs_chunks, dim=0) # [N, L]
        old_logp = torch.cat(old_logprobs_chunks, dim=0) # [N, L]
        x = (ref_logp - old_logp) * rollout.completion_mask
        kl = torch.exp(x) - x - 1
        metrics["kl"] = (kl.sum() / rollout.completion_mask.sum()).item()

    # calculate loss
    for grpo_step in range(cfg.mu):
        # update pi_theta by maximizing grpo objective 
        total_loss = 0.0
        n_clipped = 0
        optimizer.zero_grad()
        for s in range(0, N, cfg.micro_batch_size):
            rows = slice(s, s+cfg.micro_batch_size)
            ids = rollout.sequence_ids[rows]
            chunk_rows = ids.shape[0]
            mask = rollout.attention_mask[rows]
            completion_mask = rollout.completion_mask[rows]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logprobs = get_per_token_logprobs(policy, ids, mask, L)
            loss = grpo_loss(logprobs, old_logp[rows], ref_logp[rows], advantages[rows], completion_mask)
            ratio = torch.exp((logprobs.detach() - old_logp[rows]) * completion_mask)
            clipped = ((ratio < 1 - cfg.epsilon) | (ratio > 1 + cfg.epsilon)) * completion_mask
            n_clipped += clipped.sum().item()
            total_loss += loss.item() * chunk_rows / N
            
            (loss * (chunk_rows/N)).backward()
            

        metrics["clip_frac"] = n_clipped / rollout.completion_mask.sum().item()
        metrics["loss"] = total_loss
        optimizer.step()

    return metrics

        

        



def train(cfg: TrainConfig, policy=None, ref_model=None, tokenizer=None, examples=None) -> None:
    set_seed(cfg.seed)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if policy is None:
        policy = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=torch.float32).cuda()
    if ref_model is None:
        ref_model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=torch.bfloat16).cuda()
    ref_model.requires_grad_(False).eval()
    if examples is None:
        examples = load_gsm8k("train")   # D

    setup_memory(policy)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr)
    batch_iter = batches(examples, cfg.questions_per_step, seed=cfg.seed)

    logger = Logger(cfg.run_dir, config=asdict(cfg), use_wandb=cfg.use_wandb) 
    
    for step in range(cfg.num_steps):
        # sample batch Db questions from D using questions per step
        batch = next(batch_iter)
        metrics =  train_step(policy, ref_model, optimizer, tokenizer, batch, cfg)
        logger.log(metrics, step)
        if (step + 1) % cfg.save_every == 0 or step == cfg.num_steps -1:
            save_checkpoint(f"{cfg.run_dir}/checkpoints", policy, tokenizer, optimizer, step + 1)
        print(step, metrics["reward/mean"], metrics["kl"], metrics["loss"])
    logger.finish()


if __name__ == "__main__":
    cfg = TrainConfig()
    train(cfg)
