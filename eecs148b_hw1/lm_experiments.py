import argparse
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch

from eecs148b_hw1.activation import softmax
from eecs148b_hw1.tokenizer import Tokenizer
from eecs148b_hw1.transformer import TransformerLM



import matplotlib.pyplot as plt




def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Numerically stable average cross-entropy over all batch-like dimensions.
    logits: (..., vocab_size)
    targets: (...,)
    """
    max_logits = torch.max(logits, dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    target_logits = torch.gather(shifted_logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    losses = log_sum_exp - target_logits
    return losses.mean()


def get_batch(x: np.ndarray, batch_size: int, context_length: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample random contiguous subsequences from a 1D token array.
    Returns input and target tensors of shape (batch_size, context_length).
    """
    n = len(x)
    if n <= context_length:
        raise ValueError(f"Dataset length {n} must be larger than context_length {context_length}.")

    starts = np.random.randint(0, n - context_length, size=batch_size)
    inputs = np.stack([x[i:i + context_length] for i in starts])
    targets = np.stack([x[i + 1:i + context_length + 1] for i in starts])

    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
    )


def perplexity_from_loss(loss_value: float) -> float:

    return float(math.exp(min(loss_value, 20.0)))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


@dataclass
class TrainConfig:
    train_ids_path: str
    val_ids_path: str
    output_dir: str
    run_name: str
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    num_heads: int = 8
    num_layers: int = 4
    d_ff: int = 2048
    batch_size: int = 40
    num_steps: int = 4000
    learning_rate: float = 3e-4
    warmup_steps: int = 200
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    eval_interval: int = 50
    checkpoint_interval: int = 250
    num_val_batches: int = 8
    grad_clip: Optional[float] = 1.0
    seed: int = 1337
    device: str = "auto"
    overfit_single_batch: bool = False


@dataclass
class GenerationConfig:
    checkpoint_path: str
    vocab_path: str
    merges_path: str
    prompt: str
    output_text_path: Optional[str] = None
    special_token: str = "<|endoftext|>"
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    seed: int = 1337
    device: str = "auto"


def save_json(obj: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


class CSVLogger:
    def __init__(self, path: str):
        self.path = path
        self.fieldnames = [
            "step",
            "tokens_processed",
            "learning_rate",
            "train_loss",
            "train_perplexity",
            "val_loss",
            "val_perplexity",
            "grad_norm",
            "elapsed_seconds",
        ]
        self._initialized = False

    def log(self, row: Dict) -> None:
        write_header = not os.path.exists(self.path) or not self._initialized
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self._initialized = True


class JSONLLogger:
    def __init__(self, path: str):
        self.path = path

    def log(self, row: Dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def plot_loss_curve(metrics: List[Dict], out_path: str) -> None:
    if plt is None or not metrics:
        return

    steps = [m["step"] for m in metrics]
    train_losses = [m["train_loss"] for m in metrics]
    val_losses = [m["val_loss"] for m in metrics]

    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="train loss")
    plt.plot(steps, val_losses, label="val loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()




def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_ids_memmap(path: str) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def create_model(cfg: TrainConfig, device: str) -> TransformerLM:
    model = TransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        d_ff=cfg.d_ff,
    )
    return model.to(device)


def split_decay_params(model: torch.nn.Module):
    decay_params = []
    no_decay_params = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    return decay_params, no_decay_params


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay_params, no_decay_params = split_decay_params(model)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
    )


def get_lr(step: int, cfg: TrainConfig) -> float:
    if cfg.warmup_steps <= 0:
        return cfg.learning_rate
    if step <= cfg.warmup_steps:
        return cfg.learning_rate * step / cfg.warmup_steps
    return cfg.learning_rate


def evaluate(model: torch.nn.Module, val_data: np.ndarray, cfg: TrainConfig, device: str) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(cfg.num_val_batches):
            inputs, targets = get_batch(val_data, cfg.batch_size, cfg.context_length, device)
            logits = model(inputs)
            loss = cross_entropy(logits, targets)
            losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, cfg: TrainConfig,
                    step: int, best_val_loss: float, extra: Optional[Dict] = None) -> None:
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "model_config": {
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "d_model": cfg.d_model,
            "num_heads": cfg.num_heads,
            "num_layers": cfg.num_layers,
            "d_ff": cfg.d_ff,
        },
        "train_config": asdict(cfg),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)




def decode(
    model: torch.nn.Module,
    prompt_tokens: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.95,
    eos_token_id: Optional[int] = None,
    device: Optional[str] = None,
    context_length: Optional[int] = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    generated = prompt_tokens.clone().to(device)
    model.eval()

    with torch.no_grad():
        for _ in range(max_new_tokens):
            current = generated
            if context_length is not None and current.numel() > context_length:
                current = current[-context_length:]

            logits = model(current.unsqueeze(0))[0, -1]
            logits = logits / temperature
            probs = softmax(logits, dim_i=-1)

            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=0)

                keep_mask = cumulative_probs <= top_p
                if keep_mask.numel() > 0:
                    keep_mask[0] = True  # always keep at least the top token
                filtered_probs = sorted_probs * keep_mask
                filtered_probs = filtered_probs / filtered_probs.sum()
                next_token_in_sorted = torch.multinomial(filtered_probs, num_samples=1)
                next_token = sorted_indices[next_token_in_sorted]
            else:
                next_token = torch.multinomial(probs, num_samples=1)

            generated = torch.cat([generated, next_token], dim=0)

            if eos_token_id is not None and int(next_token.item()) == int(eos_token_id):
                break

    return generated


def prepare_data(text_path: str, vocab_path: str, merges_path: str, output_dir: str,
                 train_split: float = 0.9, special_token: str = "<|endoftext|>") -> Dict:
    ensure_dir(output_dir)

    tokenizer = Tokenizer.from_files(vocab_path, merges_path, special_tokens=[special_token])
    with open(text_path, "r", encoding="utf-8") as f:
        text = f.read()

    all_ids = np.array(tokenizer.encode(text), dtype=np.uint16)
    split_idx = int(train_split * len(all_ids))
    train_ids = all_ids[:split_idx]
    val_ids = all_ids[split_idx:]

    train_path = os.path.join(output_dir, "train_ids.npy")
    val_path = os.path.join(output_dir, "val_ids.npy")
    np.save(train_path, train_ids)
    np.save(val_path, val_ids)

    meta = {
        "text_path": text_path,
        "vocab_path": vocab_path,
        "merges_path": merges_path,
        "special_token": special_token,
        "num_total_tokens": int(len(all_ids)),
        "num_train_tokens": int(len(train_ids)),
        "num_val_tokens": int(len(val_ids)),
        "dtype": str(all_ids.dtype),
        "vocab_size": int(len(tokenizer.vocab)),
        "train_ids_path": train_path,
        "val_ids_path": val_path,
    }
    save_json(meta, os.path.join(output_dir, "dataset_meta.json"))
    return meta


def run_training(cfg: TrainConfig) -> Dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    run_dir = os.path.join(cfg.output_dir, cfg.run_name)
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    ensure_dir(run_dir)
    ensure_dir(checkpoints_dir)

    save_json(asdict(cfg), os.path.join(run_dir, "config.json"))

    train_data = load_ids_memmap(cfg.train_ids_path)
    val_data = load_ids_memmap(cfg.val_ids_path)

    model = create_model(cfg, device)
    optimizer = build_optimizer(model, cfg)

    csv_logger = CSVLogger(os.path.join(run_dir, "metrics.csv"))
    jsonl_logger = JSONLLogger(os.path.join(run_dir, "metrics.jsonl"))

    # optional debugging mode: repeatedly overfit one batch
    fixed_batch = None
    if cfg.overfit_single_batch:
        fixed_batch = get_batch(train_data, cfg.batch_size, cfg.context_length, device)

    metrics: List[Dict] = []
    best_val_loss = float("inf")
    best_step = 0
    start_time = time.time()

    for step in range(1, cfg.num_steps + 1):
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if fixed_batch is None:
            inputs, targets = get_batch(train_data, cfg.batch_size, cfg.context_length, device)
        else:
            inputs, targets = fixed_batch

        logits = model(inputs)
        train_loss = cross_entropy(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        train_loss.backward()

        grad_norm = None
        if cfg.grad_clip is not None:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())

        optimizer.step()

        should_eval = (step % cfg.eval_interval == 0) or (step == 1) or (step == cfg.num_steps)
        if should_eval:
            val_loss = evaluate(model, val_data, cfg, device)
            elapsed = time.time() - start_time
            tokens_processed = step * cfg.batch_size * cfg.context_length
            row = {
                "step": step,
                "tokens_processed": tokens_processed,
                "learning_rate": lr,
                "train_loss": float(train_loss.item()),
                "train_perplexity": perplexity_from_loss(float(train_loss.item())),
                "val_loss": val_loss,
                "val_perplexity": perplexity_from_loss(val_loss),
                "grad_norm": grad_norm,
                "elapsed_seconds": elapsed,
            }
            metrics.append(row)
            csv_logger.log(row)
            jsonl_logger.log(row)

            print(
                f"[step {step:5d}] "
                f"train_loss={row['train_loss']:.4f} "
                f"val_loss={row['val_loss']:.4f} "
                f"lr={lr:.6g} "
                f"tokens={tokens_processed} "
                f"elapsed={elapsed:.1f}s"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                save_checkpoint(
                    os.path.join(checkpoints_dir, "best_model.pt"),
                    model,
                    optimizer,
                    cfg,
                    step,
                    best_val_loss,
                    extra={"metric_row": row},
                )

        if step % cfg.checkpoint_interval == 0:
            save_checkpoint(
                os.path.join(checkpoints_dir, f"step_{step}.pt"),
                model,
                optimizer,
                cfg,
                step,
                best_val_loss,
            )

    save_checkpoint(
        os.path.join(checkpoints_dir, "final_model.pt"),
        model,
        optimizer,
        cfg,
        cfg.num_steps,
        best_val_loss,
    )

    curve_path = os.path.join(run_dir, "loss_curve.png")
    plot_loss_curve(metrics, curve_path)

    summary = {
        "device": device,
        "run_dir": run_dir,
        "checkpoints_dir": checkpoints_dir,
        "best_checkpoint": os.path.join(checkpoints_dir, "best_model.pt"),
        "final_checkpoint": os.path.join(checkpoints_dir, "final_model.pt"),
        "best_val_loss": best_val_loss,
        "best_val_perplexity": perplexity_from_loss(best_val_loss),
        "best_step": best_step,
        "total_tokens_processed": cfg.batch_size * cfg.context_length * cfg.num_steps,
        "wallclock_seconds": time.time() - start_time,
        "metrics_csv": os.path.join(run_dir, "metrics.csv"),
        "metrics_jsonl": os.path.join(run_dir, "metrics.jsonl"),
        "loss_curve_png": curve_path,
    }
    save_json(summary, os.path.join(run_dir, "summary.json"))
    return summary


def run_generation(cfg: GenerationConfig) -> Dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)

    tokenizer = Tokenizer.from_files(cfg.vocab_path, cfg.merges_path, special_tokens=[cfg.special_token])
    checkpoint = torch.load(cfg.checkpoint_path, map_location=device)

    if "model_config" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain model_config. Use a checkpoint produced by this script."
        )

    model_cfg = checkpoint["model_config"]
    model = TransformerLM(
        vocab_size=model_cfg["vocab_size"],
        context_length=model_cfg["context_length"],
        d_model=model_cfg["d_model"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_layers"],
        d_ff=model_cfg["d_ff"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_ids = torch.tensor(tokenizer.encode(cfg.prompt), dtype=torch.long)
    eos_id = tokenizer.special_token_to_id.get(cfg.special_token)

    out_ids = decode(
        model=model,
        prompt_tokens=prompt_ids,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        eos_token_id=eos_id,
        device=device,
        context_length=model_cfg["context_length"],
    )

    generated_text = tokenizer.decode(out_ids.tolist())

    result = {
        "checkpoint_path": cfg.checkpoint_path,
        "device": device,
        "prompt": cfg.prompt,
        "max_new_tokens": cfg.max_new_tokens,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "generated_num_tokens": int(out_ids.numel()),
        "generated_text": generated_text,
    }

    if cfg.output_text_path:
        ensure_dir(os.path.dirname(cfg.output_text_path) or ".")
        with open(cfg.output_text_path, "w", encoding="utf-8") as f:
            f.write(generated_text)
        result["output_text_path"] = cfg.output_text_path
        save_json(result, cfg.output_text_path + ".json")

    return result

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Section 7.2 experiment runner: prepare token IDs, train with AdamW + warmup, and generate text."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_prepare = subparsers.add_parser("prepare-data", help="Tokenize a text corpus and save train/val .npy arrays.")
    p_prepare.add_argument("--text-path", required=True)
    p_prepare.add_argument("--vocab-path", required=True)
    p_prepare.add_argument("--merges-path", required=True)
    p_prepare.add_argument("--output-dir", required=True)
    p_prepare.add_argument("--train-split", type=float, default=0.9)
    p_prepare.add_argument("--special-token", default="<|endoftext|>")

    p_train = subparsers.add_parser("train", help="Train a TinyStories LM experiment.")
    p_train.add_argument("--train-ids-path", required=True)
    p_train.add_argument("--val-ids-path", required=True)
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--run-name", required=True)
    p_train.add_argument("--vocab-size", type=int, default=10000)
    p_train.add_argument("--context-length", type=int, default=256)
    p_train.add_argument("--d-model", type=int, default=512)
    p_train.add_argument("--num-heads", type=int, default=8)
    p_train.add_argument("--num-layers", type=int, default=4)
    p_train.add_argument("--d-ff", type=int, default=2048)
    p_train.add_argument("--batch-size", type=int, default=40)
    p_train.add_argument("--num-steps", type=int, default=4000)
    p_train.add_argument("--learning-rate", type=float, default=3e-4)
    p_train.add_argument("--warmup-steps", type=int, default=200)
    p_train.add_argument("--beta1", type=float, default=0.9)
    p_train.add_argument("--beta2", type=float, default=0.95)
    p_train.add_argument("--eps", type=float, default=1e-8)
    p_train.add_argument("--weight-decay", type=float, default=0.1)
    p_train.add_argument("--eval-interval", type=int, default=50)
    p_train.add_argument("--checkpoint-interval", type=int, default=250)
    p_train.add_argument("--num-val-batches", type=int, default=8)
    p_train.add_argument("--grad-clip", type=float, default=1.0)
    p_train.add_argument("--seed", type=int, default=1337)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--overfit-single-batch", action="store_true")

    p_gen = subparsers.add_parser("generate", help="Generate text from a checkpoint produced by this script.")
    p_gen.add_argument("--checkpoint-path", required=True)
    p_gen.add_argument("--vocab-path", required=True)
    p_gen.add_argument("--merges-path", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--output-text-path", default=None)
    p_gen.add_argument("--special-token", default="<|endoftext|>")
    p_gen.add_argument("--max-new-tokens", type=int, default=256)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--seed", type=int, default=1337)
    p_gen.add_argument("--device", default="auto")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "prepare-data":
        result = prepare_data(
            text_path=args.text_path,
            vocab_path=args.vocab_path,
            merges_path=args.merges_path,
            output_dir=args.output_dir,
            train_split=args.train_split,
            special_token=args.special_token,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == "train":
        cfg = TrainConfig(
            train_ids_path=args.train_ids_path,
            val_ids_path=args.val_ids_path,
            output_dir=args.output_dir,
            run_name=args.run_name,
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            d_ff=args.d_ff,
            batch_size=args.batch_size,
            num_steps=args.num_steps,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            beta1=args.beta1,
            beta2=args.beta2,
            eps=args.eps,
            weight_decay=args.weight_decay,
            eval_interval=args.eval_interval,
            checkpoint_interval=args.checkpoint_interval,
            num_val_batches=args.num_val_batches,
            grad_clip=args.grad_clip,
            seed=args.seed,
            device=args.device,
            overfit_single_batch=args.overfit_single_batch,
        )
        result = run_training(cfg)
        print(json.dumps(result, indent=2))
        return

    if args.command == "generate":
        cfg = GenerationConfig(
            checkpoint_path=args.checkpoint_path,
            vocab_path=args.vocab_path,
            merges_path=args.merges_path,
            prompt=args.prompt,
            output_text_path=args.output_text_path,
            special_token=args.special_token,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            device=args.device,
        )
        result = run_generation(cfg)
        print(result["generated_text"])
        if result.get("output_text_path"):
            print(f"\nSaved generated text to {result['output_text_path']}")
        return

    raise RuntimeError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
