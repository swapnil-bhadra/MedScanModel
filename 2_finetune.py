"""
Step 2 — Fine-tune BioGPT on Medical Q&A
"""

# ── ALL IMPORTS stay at the top (OUTSIDE the guard) ──────────────────────────
import json, os, sys, math
from pathlib import Path
import subprocess

def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs, "-q"])

import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                           TrainingArguments, Trainer, DataCollatorForLanguageModeling)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

# ── ALL CONSTANTS stay at the top (OUTSIDE the guard) ────────────────────────
MODEL_NAME    = "microsoft/BioGPT-Large"
DATA_DIR      = Path("data")
OUTPUT_DIR    = Path("model_output")
FINAL_DIR     = Path("medscan_model")
MAX_LENGTH    = 256
BATCH_SIZE    = 1
GRAD_ACCUM    = 16
EPOCHS        = 3
LR            = 2e-4
WARMUP_RATIO  = 0.05
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05

OUTPUT_DIR.mkdir(exist_ok=True)
FINAL_DIR.mkdir(exist_ok=True)

# ── HELPER FUNCTIONS stay at the top (OUTSIDE the guard) ─────────────────────
def load_json(path):
    with open(path) as f:
        return json.load(f)

# tokeniser is not loaded yet here, so tokenise() is defined inside the guard


# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
# ── EVERYTHING THAT *RUNS* goes INSIDE this guard ────────
# ▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()

    # ── 1. Load data ──────────────────────────────────────
    print("▸ Loading dataset…")
    train_raw = load_json(DATA_DIR / "train.json")
    val_raw   = load_json(DATA_DIR / "val.json")
    print(f"  Train: {len(train_raw):,}  |  Val: {len(val_raw):,}")

    # ── 2. Tokenizer ──────────────────────────────────────
    print(f"▸ Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 3. Tokenise function (needs tokenizer, so defined here) ──
    def make_prompt(example):
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['response']}{tokenizer.eos_token}"
        )

    def tokenise(examples):
        texts = [make_prompt({"instruction": i, "response": r})
                 for i, r in zip(examples["instruction"], examples["response"])]
        out = tokenizer(texts, truncation=True, max_length=MAX_LENGTH,
                        padding="max_length")
        out["labels"] = out["input_ids"].copy()
        return out

    # ── 4. Build datasets ─────────────────────────────────
    print("▸ Tokenising…")
    train_ds = Dataset.from_list(train_raw).map(
        tokenise, batched=True, remove_columns=["instruction", "response"])
    val_ds   = Dataset.from_list(val_raw).map(
        tokenise, batched=True, remove_columns=["instruction", "response"])
    train_ds.set_format("torch")
    val_ds.set_format("torch")

 # ── 5. Load model ─────────────────────────────────────
    import subprocess
    subprocess.check_call(["pip", "install", "bitsandbytes", "-q"])

    print(f"▸ Loading model: {MODEL_NAME}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        load_in_8bit=True,    # ← cuts VRAM usage in half
    )
    
    # bitsandbytes handles device placement automatically

    # ── 6. Apply LoRA ─────────────────────────────────────
    lora_cfg = LoraConfig(
        task_type      = TaskType.CAUSAL_LM,
        r              = LORA_R,
        lora_alpha     = LORA_ALPHA,
        lora_dropout   = LORA_DROPOUT,
        target_modules = ["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ── 7. Training arguments ─────────────────────────────
    steps_per_epoch = math.ceil(len(train_ds) / (BATCH_SIZE * GRAD_ACCUM))

    training_args = TrainingArguments(
        output_dir                  = str(OUTPUT_DIR),
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        gradient_accumulation_steps = GRAD_ACCUM,
        learning_rate               = LR,
        warmup_ratio                = WARMUP_RATIO,
        lr_scheduler_type           = "cosine",
        fp16                        = False,
        logging_steps               = 50,
        eval_strategy               = "epoch",
        save_strategy               = "epoch",
        load_best_model_at_end      = True,
        metric_for_best_model       = "eval_loss",
        greater_is_better           = False,
        report_to                   = "none",
        dataloader_num_workers      = 0,      # ← Windows fix
        remove_unused_columns       = False,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # ── 8. Trainer ────────────────────────────────────────
    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = train_ds,
        eval_dataset  = val_ds,
        data_collator = collator,
    )

    # ── 9. Train ──────────────────────────────────────────
    print(f"\n▸ Starting training…")
    print(f"  Steps/epoch: {steps_per_epoch} | Total: {steps_per_epoch * EPOCHS}")
    trainer.train()

    # ── 10. Save ──────────────────────────────────────────
    print(f"\n▸ Saving model to: {FINAL_DIR}")
    model.save_pretrained(FINAL_DIR)
    tokenizer.save_pretrained(FINAL_DIR)

    with open(FINAL_DIR / "training_meta.json", "w") as f:
        json.dump({
            "base_model": MODEL_NAME,
            "method":     "LoRA",
            "dataset":    "PubMedQA",
            "train_size": len(train_ds),
            "val_size":   len(val_ds),
            "epochs":     EPOCHS,
            "max_length": MAX_LENGTH,
            "lora_r":     LORA_R,
            "lora_alpha": LORA_ALPHA,
        }, f, indent=2)

    print(f"\n✔ Done! Model saved to {FINAL_DIR}/")
    print("▸ Next: python 3_evaluate.py")