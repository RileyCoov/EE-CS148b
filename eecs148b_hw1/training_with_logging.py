import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, Optional
from tqdm import tqdm
import regex as re

import matplotlib.pyplot as plt
import numpy as np
import torch

from eecs148b_hw1.activation import softmax
from eecs148b_hw1.transformer import TransformerLM
from eecs148b_hw1.tokenizer import Tokenizer, PAT



def cross_entropy(logits, targets):
    max_logits = torch.max(logits, dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits

    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    target_logits = torch.gather(
        shifted_logits, dim=-1, index=targets.unsqueeze(-1)
    ).squeeze(-1)

    losses = log_sum_exp - target_logits
    return losses.mean()



def data_loading(x, batch_size, context_length, device=None):
    n = len(x)
    starts = np.random.randint(0, n - context_length, size=batch_size)

    inputs = np.stack([x[i: i + context_length] for i in starts])
    targets = np.stack([x[i + 1: i + context_length + 1] for i in starts])

    inputs = torch.tensor(inputs, dtype=torch.long, device=device)
    targets = torch.tensor(targets, dtype=torch.long, device=device)
    return inputs, targets


@dataclass
class RunConfig:
    vocab_size: int
    context_length: int
    d_model: int
    num_heads: int
    num_layers: int
    d_ff: int
    batch_size: int
    learning_rate: float
    num_steps: int
    log_interval: int
    checkpoint_interval: int
    device: str


class ExperimentLogger:
    def __init__(self, run_dir: str, config: Dict[str, Any]):
        self.run_dir = run_dir
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, "checkpoints"), exist_ok=True)

        self.metrics_csv = os.path.join(self.run_dir, "metrics.csv")
        self.metrics_jsonl = os.path.join(self.run_dir, "metrics.jsonl")
        self.config_json = os.path.join(self.run_dir, "config.json")
        self.summary_json = os.path.join(self.run_dir, "summary.json")
        self.curve_png = os.path.join(self.run_dir, "loss_curve.png")

        self.history = []
        self.best_val_loss = float("inf")
        self.start_time = time.time()

        with open(self.config_json, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        with open(self.metrics_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step",
                    "tokens_seen",
                    "train_loss",
                    "val_loss",
                    "elapsed_sec",
                ],
            )
            writer.writeheader()

    def log(self, step: int, tokens_seen: int, train_loss: float, val_loss: float):
        elapsed_sec = time.time() - self.start_time
        row = {
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "elapsed_sec": float(elapsed_sec),
        }
        self.history.append(row)

        with open(self.metrics_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step",
                    "tokens_seen",
                    "train_loss",
                    "val_loss",
                    "elapsed_sec",
                ],
            )
            writer.writerow(row)

        with open(self.metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_curve(self):
        if not self.history:
            return

        steps = [row["step"] for row in self.history]
        train_losses = [row["train_loss"] for row in self.history]
        val_losses = [row["val_loss"] for row in self.history]

        plt.figure(figsize=(8, 5))
        plt.plot(steps, train_losses, label="train_loss")
        plt.plot(steps, val_losses, label="val_loss")
        plt.xlabel("Gradient step")
        plt.ylabel("Loss")
        plt.title("Training and validation loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.curve_png, dpi=200)
        plt.close()

    def save_summary(self):
        summary = {
            "best_val_loss": self.best_val_loss,
            "total_wallclock_sec": time.time() - self.start_time,
            "num_logged_points": len(self.history),
            "finished_at": datetime.now().isoformat(),
        }
        with open(self.summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)



def evaluate(model, val_data, batch_size, context_length, device):
    model.eval()
    with torch.no_grad():
        val_inputs, val_targets = data_loading(
            val_data,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )
        val_logits = model(val_inputs)
        val_loss = cross_entropy(val_logits, val_targets)
    model.train()
    return val_loss.item()



def training_together(
    train_data,
    val_data,
    vocab_size,
    context_length,
    d_model,
    num_heads,
    num_layers,
    d_ff,
    batch_size,
    learning_rate,
    num_steps,
    device,
    checkpoint_path,
    log_interval,
    checkpoint_interval=None,
    run_name=None,
):
    if checkpoint_interval is None:
        checkpoint_interval = log_interval * 5

    run_name = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(checkpoint_path, run_name)
    os.makedirs(run_dir, exist_ok=True)

    config = RunConfig(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_steps=num_steps,
        log_interval=log_interval,
        checkpoint_interval=checkpoint_interval,
        device=str(device),
    )
    logger = ExperimentLogger(run_dir=run_dir, config=asdict(config))

    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        d_ff=d_ff,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_ckpt_path = os.path.join(run_dir, "checkpoints", "best_model.pt")
    last_ckpt_path = os.path.join(run_dir, "checkpoints", "last_model.pt")

    for step in range(1, num_steps + 1):
        inputs, targets = data_loading(
            train_data,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )

        logits = model(inputs)
        loss = cross_entropy(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % log_interval == 0 or step == 1 or step == num_steps:
            train_loss = loss.item()
            val_loss = evaluate(
                model=model,
                val_data=val_data,
                batch_size=batch_size,
                context_length=context_length,
                device=device,
            )
            tokens_seen = step * batch_size * context_length
            logger.log(
                step=step,
                tokens_seen=tokens_seen,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            logger.save_curve()

            print(
                f"[step {step:6d}] "
                f"tokens={tokens_seen:10d} "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"elapsed={logger.history[-1]['elapsed_sec']:.1f}s"
            )

            if val_loss < logger.best_val_loss:
                logger.best_val_loss = val_loss
                torch.save(
                    {
                        "step": step,
                        "model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "config": asdict(config),
                        "best_val_loss": val_loss,
                    },
                    best_ckpt_path,
                )

        if step % checkpoint_interval == 0:
            step_ckpt = os.path.join(run_dir, "checkpoints", f"step_{step}.pt")
            torch.save(
                {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": asdict(config),
                },
                step_ckpt,
            )
            torch.save(
                {
                    "step": step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": asdict(config),
                },
                last_ckpt_path,
            )

    final_model_path = os.path.join(run_dir, "checkpoints", "final_model.pt")
    torch.save(
        {
            "step": num_steps,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": asdict(config),
            "best_val_loss": logger.best_val_loss,
        },
        final_model_path,
    )

    logger.save_curve()
    logger.save_summary()

    return {
        "model": model,
        "run_dir": run_dir,
        "best_checkpoint": best_ckpt_path,
        "final_checkpoint": final_model_path,
        "metrics_csv": logger.metrics_csv,
        "metrics_jsonl": logger.metrics_jsonl,
        "curve_png": logger.curve_png,
        "summary_json": logger.summary_json,
    }



def decode(model, prompt_tokens, max_tokens=50, temperature=1.0, top_p=0.9, eos_token_id=None, device=None):
    generated = prompt_tokens.clone().to(device)

    for _ in range(max_tokens):
        logits = model(generated.unsqueeze(0))
        logits = logits[0, -1]

        logits = logits / temperature
        probs = softmax(logits, dim_i=-1)

        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=0)

            keep_mask = cumulative_probs <= top_p
            keep_mask[0] = True
            sorted_probs = sorted_probs * keep_mask
            sorted_probs = sorted_probs / sorted_probs.sum()

            next_token = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_indices[next_token]
        else:
            next_token = torch.multinomial(probs, num_samples=1)

        generated = torch.cat([generated, next_token], dim=0)

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break
    return generated

def fast_encode_corpus(tokenizer, text, dtype=np.uint16):
    ids = []
    cache = {}

    if tokenizer.special_tokens:
        specials = sorted(tokenizer.special_tokens, key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(tok) for tok in specials) + ")"
        parts = re.split(pattern, text)
    else:
        parts = [text]

    for part in tqdm(parts, desc="Encoding parts"):
        if not part:
            continue

        if part in tokenizer.special_token_to_id:
            ids.append(tokenizer.special_token_to_id[part])
            continue

        for m in re.finditer(PAT, part):
            pretok = m.group(0)

            enc = cache.get(pretok)
            if enc is None:
                enc = tokenizer._encode_pretoken(pretok)
                cache[pretok] = enc

            ids.extend(enc)

    return np.array(ids, dtype=dtype)



tokenizer = Tokenizer.from_files(
    "/Users/Riley/Desktop/148DL/hw1/eecs148b_hw1/tinystories_vocab.txt",
    "/Users/Riley/Desktop/148DL/hw1/eecs148b_hw1/tinystories_merges.txt",
    special_tokens=["<|endoftext|>"]
)

print("WE get to this part1")
with open("/Users/Riley/Desktop/148DL/hw1/data/TinyStoriesV2-GPT4-train.txt", "r", encoding="utf-8") as f:
    text = f.read()


print("WE get to this part2")
all_ids = fast_encode_corpus(tokenizer, text, dtype=np.uint16)


print("WE get to this part3")
split_idx = int(0.9 * len(all_ids))
train_ids = all_ids[:split_idx]
val_ids = all_ids[split_idx:]

print("train tokens:", len(train_ids))
print("val tokens:", len(val_ids))

np.save("tinystories_train_ids.npy", train_ids)
np.save("tinystories_val_ids.npy", val_ids)

out = training_together(
    train_data=train_ids,
    val_data=val_ids,
    vocab_size=10000,
    context_length=256,
    d_model=512,
    num_heads=8,
    num_layers=4,
    d_ff=2048,
    batch_size=40,
    learning_rate=3e-4,
    num_steps=4000,
    device="mps",   # or "cuda" / "cpu"
    checkpoint_path="runs",
    log_interval=50,
    checkpoint_interval=250,
    run_name="baseline",
)

print(out["run_dir"])
print(out["curve_png"])