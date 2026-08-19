"""
Luna Light 1 — Training Script
Based on NVIDIA Skills:
- nemotron-customize -> SFT/PEFT pipeline
- nemo-automodel-recipe-development -> recipe builder pattern
- modelopt-optimization -> quantization after training
- data-designer -> dataset generation

Can run:
- Locally with GPU: python training/train.py --config training/config/lora_config.yaml
- On Railway as one-off job (CPU, slower but works for tiny model with small steps): railway run python training/train.py --cpu-mode
- Via HuggingFace Trainer + PEFT (implemented)

Railway $5 trial strategy:
- Avoid full fine-tune on Railway (no GPU). Use LoRA.
- Either train locally then push adapter to HF Hub or include in repo (if small).
- Or use Railway job with CPU for demonstration (max_steps=50)
"""

import argparse
import os
import json
import yaml
from pathlib import Path

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def prepare_datasets(config, tokenizer):
    from datasets import load_dataset

    # Support both our simple JSONL and NeMo pattern
    train_file = config.get("dataset", {}).get("data_files", {}).get("train", "training/dataset/train.jsonl")
    val_file = config.get("validation_dataset", {}).get("data_files", "training/dataset/val.jsonl")

    # If files don't exist, generate them
    if not os.path.exists(train_file):
        print("[Luna] Dataset not found, generating with generate_dataset.py...")
        import subprocess
        subprocess.run(["python", "training/dataset/generate_dataset.py"], check=True)

    print(f"[Luna] Loading datasets: {train_file}, {val_file}")
    dataset = load_dataset("json", data_files={"train": train_file, "validation": val_file})
    print(dataset)

    def tokenize_fn(examples):
        # examples has 'messages' list
        # Apply chat template
        texts = []
        for msgs in examples["messages"]:
            # Use tokenizer chat template
            try:
                text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                # Fallback manual
                text = ""
                for m in msgs:
                    text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            texts.append(text)
        tokens = tokenizer(texts, truncation=True, max_length=2048, padding=False)
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)
    return tokenized

def train_lora(config_path, cpu_mode=False):
    print(f"🌙 Luna Light 1 Training — Config: {config_path} — CPU mode: {cpu_mode}")
    config = load_config(config_path)

    # --- Builder pattern (NeMo AutoModel style) ---
    # 1. Model builder
    model_id = config["model"]["name_or_path"]
    print(f"[Builder] Model: {model_id}")

    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model
    torch_dtype = torch.float32 if cpu_mode else torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # 2. PEFT builder
    peft_cfg = config.get("peft", {})
    print(f"[Builder] PEFT LoRA r={peft_cfg.get('r')} alpha={peft_cfg.get('lora_alpha')}")
    lora_config = LoraConfig(
        r=peft_cfg.get("r", 16),
        lora_alpha=peft_cfg.get("lora_alpha", 32),
        lora_dropout=peft_cfg.get("lora_dropout", 0.05),
        target_modules=peft_cfg.get("target_modules", ["q_proj", "v_proj"]),
        task_type="CAUSAL_LM",
        bias=peft_cfg.get("bias", "none"),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. Dataset builder
    tokenized_ds = prepare_datasets(config, tokenizer)

    # 4. Optimizer / Scheduler builders are handled by Trainer args, but we respect config
    lr = config.get("optimizer", {}).get("lr", 2e-4)
    max_steps = config.get("step_scheduler", {}).get("max_steps", 500)
    if cpu_mode:
        max_steps = min(max_steps, 50)  # limit for Railway trial
        print(f"[Luna] CPU mode: limiting max_steps to {max_steps} for Railway $5 trial")

    output_dir = config.get("checkpoint", {}).get("save_dir", "training/output/lora_adapter")
    os.makedirs(output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=config.get("dataloader", {}).get("batch_size", 1),
        gradient_accumulation_steps=config.get("step_scheduler", {}).get("grad_accumulation_steps", 4),
        max_steps=max_steps,
        logging_steps=config.get("step_scheduler", {}).get("log_interval", 10),
        save_steps=config.get("step_scheduler", {}).get("checkpoint_interval", 100),
        eval_steps=config.get("step_scheduler", {}).get("val_check_interval", 50),
        evaluation_strategy="steps",
        save_strategy="steps",
        learning_rate=lr,
        weight_decay=config.get("optimizer", {}).get("weight_decay", 0.01),
        bf16=False if cpu_mode else True,
        fp16=False,
        lr_scheduler_type="cosine",
        warmup_steps=config.get("lr_scheduler", {}).get("num_warmup_steps", 20),
        report_to="none",
        push_to_hub=False,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("[Luna] Starting training... 🌙✨")
    trainer.train()

    print(f"[Luna] Saving adapter to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save chat template info
    with open(os.path.join(output_dir, "README.md"), "w") as f:
        f.write("# Luna Light 1 LoRA Adapter\nTrained with PEFT LoRA on Qwen2-0.5B-Instruct\nBase model: Qwen2-0.5B-Instruct\nPersona: Luna Light 1 🌙 — small light big help\n")

    # Optional quantization hint (modelopt skill)
    print("[Luna] Training complete! To quantize for Railway CPU (modelopt skill):")
    print(f"  python training/quantize.py --adapter {output_dir} --base {model_id}")

    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/config/lora_config.yaml")
    parser.add_argument("--cpu-mode", action="store_true", help="Run on CPU, limited steps for Railway trial")
    args = parser.parse_args()
    train_lora(args.config, cpu_mode=args.cpu_mode)
