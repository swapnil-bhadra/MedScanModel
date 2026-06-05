"""
Step 1 — Download & Prepare Medical Dataset
────────────────────────────────────────────
Uses PubMedQA (free, no sign-up required) from HuggingFace.
PubMedQA contains 211k biomedical Q&A pairs derived from PubMed abstracts.

We reformat it into instruction-style pairs suitable for fine-tuning:
  INPUT:  "Medical context: <abstract>  Question: <question>"
  OUTPUT: "<long_answer>"

Run:
  python 1_prepare_dataset.py
"""

import json
import os
import random
from pathlib import Path

# ── install deps if missing ───────────────────────────────────────────────────
import subprocess, sys
def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs, "-q"])

try:
    from datasets import load_dataset
except ImportError:
    print("Installing datasets…")
    pip("datasets")
    from datasets import load_dataset

try:
    import pandas as pd
except ImportError:
    pip("pandas")
    import pandas as pd

# ── config ────────────────────────────────────────────────────────────────────
OUT_DIR        = Path("data")
TRAIN_FILE     = OUT_DIR / "train.json"
VAL_FILE       = OUT_DIR / "val.json"
MAX_TRAIN      = 10_000   # increase if you have time/VRAM
MAX_VAL        = 500
SEED           = 42
random.seed(SEED)

OUT_DIR.mkdir(exist_ok=True)


def format_example(row: dict) -> dict | None:
    """Convert a PubMedQA row to instruction format."""
    question   = row.get("question", "").strip()
    context    = row.get("context", {})
    long_ans   = row.get("long_answer", "").strip()
    final_dec  = row.get("final_decision", "").strip()   # yes / no / maybe

    if not question or not long_ans or len(long_ans) < 30:
        return None

    # Build context string from abstract sentences
    ctx_texts = []
    if isinstance(context, dict):
        for label, sentences in context.items():
            if isinstance(sentences, list):
                ctx_texts.append(f"{label}: {' '.join(sentences)}")
            elif isinstance(sentences, str):
                ctx_texts.append(f"{label}: {sentences}")
    ctx_str = " ".join(ctx_texts)[:800]   # cap context length

    instruction = (
        f"You are a medical expert. Analyse the following biomedical context "
        f"and answer the question with a clear, evidence-based explanation.\n\n"
        f"Context: {ctx_str}\n\n"
        f"Question: {question}"
    )

    response = long_ans
    if final_dec:
        response = f"Answer: {final_dec.capitalize()}.\n\n{long_ans}"

    return {"instruction": instruction, "response": response}


def main():
    print("▸ Loading PubMedQA dataset from HuggingFace…")
    # pqa_labeled: 1k human-labelled  |  pqa_unlabeled: 61k  |  pqa_artificial: 211k
    ds = load_dataset("pubmed_qa", "pqa_labeled", split="train", trust_remote_code=True)
    print(f"  Loaded {len(ds):,} rows")

    examples = []
    for row in ds:
        ex = format_example(row)
        if ex:
            examples.append(ex)

    print(f"  Formatted {len(examples):,} usable examples")

    random.shuffle(examples)
    train_data = examples[:MAX_TRAIN]
    val_data   = examples[MAX_TRAIN: MAX_TRAIN + MAX_VAL]

    # If dataset is smaller than limits, use 90/10 split
    if len(examples) < MAX_TRAIN + MAX_VAL:
        split = int(len(examples) * 0.9)
        train_data = examples[:split]
        val_data   = examples[split:]

    with open(TRAIN_FILE, "w") as f:
        json.dump(train_data, f, indent=2)
    with open(VAL_FILE, "w") as f:
        json.dump(val_data, f, indent=2)

    print(f"\n✔ Saved {len(train_data):,} training examples  →  {TRAIN_FILE}")
    print(f"✔ Saved {len(val_data):,} validation examples  →  {VAL_FILE}")

    # Quick preview
    print("\n── Sample example ──────────────────────────────────────────")
    ex = train_data[0]
    print("INSTRUCTION:", ex["instruction"][:300], "…")
    print("RESPONSE:",    ex["response"][:200],    "…")
    print("────────────────────────────────────────────────────────────")
    print("\n▸ Next step: run  python 2_finetune.py")


if __name__ == "__main__":
    main()
