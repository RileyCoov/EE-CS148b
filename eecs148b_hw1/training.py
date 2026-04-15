import torch
import torch.nn as nn
import math
import numpy as np
from eecs148b_hw1.transformer import TransformerLM
from eecs148b_hw1.activation import softmax
import os


def cross_entropy(logits, targets):
    #shifting like done with softmax
    max_logits = torch.max(logits, dim=-1, keepdim=True).values
    shifted_logits = logits - max_logits

    log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    target_logits = torch.gather(shifted_logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    losses = log_sum_exp - target_logits
    return losses.mean()

def data_loading(x, batch_size, context_length, device=None):
    n = len(x)
    starts = np.random.randint(0, n-context_length, size=batch_size)

    inputs = np.stack([x[i : i + context_length] for i in starts])
    targets = np.stack([x[i + 1 : i + context_length + 1] for i in starts])

    inputs = torch.tensor(inputs, dtype=torch.long, device=device)
    targets = torch.tensor(targets, dtype=torch.long, device=device)

    return inputs, targets

def training_together(train_data, val_data, vocab_size, context_length, d_model,
                       num_heads, num_layers, d_ff, batch_size, learning_rate, 
                       num_steps, device, checkpoint_path, log_interval):
    model = TransformerLM(vocab_size=vocab_size, context_length=context_length,
                          d_model=d_model, num_heads=num_heads,
                          num_layers=num_layers, d_ff=d_ff).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)


    for step in range(1, num_steps + 1):
        inputs, targets = data_loading(train_data, batch_size=batch_size, context_length=context_length, device=device)
        
        logits = model(inputs)
        loss = cross_entropy(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % log_interval == 0:
            with torch.no_grad():
                val_inputs, val_targets = data_loading(val_data, batch_size, context_length, device)
                val_logits = model(val_inputs)
                val_loss = cross_entropy(val_logits, val_targets)
                print(f"[Step {step}] Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}")

        if checkpoint_path and step % (log_interval * 5) == 0:
            ckpt_file = os.path.join(checkpoint_path, f"ckpt_step_{step}.pt")
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }, ckpt_file)
            print(f"Saved checkpoint to {ckpt_file}")
    
    if checkpoint_path:
        final_ckpt = os.path.join(checkpoint_path, "final_model.pt")
        torch.save(model.state_dict(), final_ckpt)
        print(f"Training complete. Model saved to {final_ckpt}")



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

            sorted_probs[cumulative_probs > top_p] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()

            next_token = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_indices[next_token]
        else:
            next_token = torch.multinomial(probs, num_samples=1)
        
        generated = torch.cat([generated, next_token], dim=0)

        if eos_token_id is not None and next_token.item() == eos_token_id:
            break
    return generated
