"""
Luna Light 1 — Trainer FROM SCRATCH
Pure PyTorch training loop, no HF Trainer.

Implements:
- AdamW optimizer (decay vs no-decay split)
- Cosine LR schedule with warmup
- Gradient accumulation
- Clip grad norm
- Eval loop
- Checkpointing

This is how models are actually trained per nanoGPT, TinyGPT.

Railway-friendly: works on CPU, small batch, logs.
"""

import os
import math
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .config import LunaConfig
from .model import LunaGPT

class Trainer:
    def __init__(self, config: LunaConfig, model: LunaGPT, train_dataset, val_dataset, device):
        self.config = config
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device

        self.optimizer = model.configure_optimizers(
            weight_decay=config.weight_decay,
            learning_rate=config.learning_rate,
            betas=(config.beta1, config.beta2),
            device_type=device
        )

        # LR scheduler will be manual cosine

    def get_lr(self, it):
        # cosine with warmup
        if it < self.config.warmup_iters:
            return self.config.learning_rate * it / self.config.warmup_iters
        if it > self.config.max_iters:
            return self.config.min_lr
        decay_ratio = (it - self.config.warmup_iters) / (self.config.max_iters - self.config.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)

    @torch.no_grad()
    def estimate_loss(self):
        out = {}
        self.model.eval()
        for split, dataset in [("train", self.train_dataset), ("val", self.val_dataset)]:
            loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
            losses = []
            for i, (x,y) in enumerate(loader):
                if i >= self.config.eval_iters:
                    break
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                losses.append(loss.item())
            out[split] = sum(losses) / max(1, len(losses))
        self.model.train()
        return out

    def train(self, output_dir="training_data/checkpoints", start_iter=0):
        os.makedirs(output_dir, exist_ok=True)
        train_loader = DataLoader(self.train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=0)
        train_iter = iter(train_loader)

        best_val_loss = float('inf')
        t0 = time.time()

        print(f"[Trainer] Starting training {self.config.max_iters} iters, effective batch {self.config.batch_size * self.config.gradient_accumulation_steps}")
        print(f"[Trainer] Device {self.device}, model {self.model.get_num_params()/1e6:.2f}M params")

        for iter_num in range(start_iter, self.config.max_iters):
            # LR
            lr = self.get_lr(iter_num)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

            # eval
            if iter_num % self.config.eval_interval == 0:
                losses = self.estimate_loss()
                print(f"iter {iter_num}: train loss {losses['train']:.4f} val loss {losses['val']:.4f} lr {lr:.2e}")
                if losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    ckpt_path = os.path.join(output_dir, f"best_{iter_num}.pt")
                    torch.save({
                        "model": self.model.state_dict(),
                        "config": self.config,
                        "iter": iter_num,
                        "best_val_loss": best_val_loss,
                    }, ckpt_path)
                    print(f"  -> saved best to {ckpt_path}")

            # forward + backward with grad accum
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0

            for micro_step in range(self.config.gradient_accumulation_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x, y = x.to(self.device), y.to(self.device)
                logits, loss = self.model(x, y)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                loss_accum += loss.item()

            # clip grad
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

            if iter_num % self.config.log_interval == 0:
                dt = time.time() - t0
                t0 = time.time()
                print(f"iter {iter_num} | loss {loss_accum:.4f} | lr {lr:.2e} | {dt*1000:.0f}ms")

        # final save
        final_path = os.path.join(output_dir, "final.pt")
        torch.save({"model": self.model.state_dict(), "config": self.config}, final_path)
        print(f"[Trainer] Done — saved final to {final_path}")
        return final_path


class SFTTrainer(Trainer):
    """Same but with lower LR and masked loss for assistant only (optional)"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Override LR for finetune
        self.config.learning_rate = self.config.ft_learning_rate

    def get_lr(self, it):
        # For SFT, simpler: constant with cosine decay down to min_lr over ft_max_iters
        max_iters = self.config.ft_max_iters
        warmup = min(50, max_iters // 5)
        if it < warmup:
            return self.config.learning_rate * it / warmup
        decay_ratio = (it - warmup) / (max_iters - warmup)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)

# Helper to run full training pipeline
def run_pretrain(config: LunaConfig, train_ds, val_ds, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu")
    model = LunaGPT(config)
    trainer = Trainer(config, model, train_ds, val_ds, device)
    return trainer.train(output_dir=output_dir)

def run_sft(config: LunaConfig, train_ds, val_ds, checkpoint_path, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu")
    model = LunaGPT(config)
    # Load pretrained
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[SFT] Loading pretrained from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model"])
    model.to(device)
    # Change iters
    orig_max = config.max_iters
    config.max_iters = config.ft_max_iters
    trainer = SFTTrainer(config, model, train_ds, val_ds, device)
    result = trainer.train(output_dir=output_dir)
    config.max_iters = orig_max
    return result
