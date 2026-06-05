"""
Step 3 — Evaluate the Fine-tuned Model
───────────────────────────────────────
Runs your trained model on the validation set and on custom prompts.
Reports perplexity and lets you test interactively.

Run:
  python 3_evaluate.py
"""

import json, sys, math
from pathlib import Path

import subprocess
def pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs, "-q"])

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from peft import PeftModel, PeftConfig
except ImportError:
    pip("torch", "transformers", "peft", "accelerate")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from peft import PeftModel, PeftConfig

# ── config ────────────────────────────────────────────────────────────────────
MODEL_DIR  = Path("medscan_model")
DATA_DIR   = Path("data")
MAX_LENGTH = 512
MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.3     # lower = more deterministic / clinical
TOP_P          = 0.85


# ── load model ────────────────────────────────────────────────────────────────
print("▸ Loading fine-tuned model…")
if not MODEL_DIR.exists():
    print("✘ medscan_model/ not found. Run 2_finetune.py first.")
    sys.exit(1)

meta_path = MODEL_DIR / "training_meta.json"
if meta_path.exists():
    with open(meta_path) as f:
        meta = json.load(f)
    print(f"  Base: {meta['base_model']}  |  Dataset: {meta['dataset']}")
    print(f"  Trained for {meta['epochs']} epochs on {meta['train_size']:,} examples")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load with LoRA weights merged
config     = PeftConfig.from_pretrained(MODEL_DIR)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

base_model = AutoModelForCausalLM.from_pretrained(
    config.base_model_name_or_path,
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32,
)
base_model = base_model.to(device)

model = PeftModel.from_pretrained(base_model, MODEL_DIR)
model = model.merge_and_unload()   # merge LoRA into base for faster inference
model.eval()
print("✔ Model loaded and LoRA merged")


# ── perplexity on val set ─────────────────────────────────────────────────────
def compute_perplexity(data_path: Path, n_samples: int = 100) -> float:
    with open(data_path) as f:
        samples = json.load(f)[:n_samples]

    total_loss, total_tokens = 0.0, 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for ex in samples:
            text = (f"### Instruction:\n{ex['instruction']}\n\n"
                    f"### Response:\n{ex['response']}")
            enc  = tokenizer(text, return_tensors="pt",
                             truncation=True, max_length=MAX_LENGTH).to(device)
            out  = model(**enc, labels=enc["input_ids"])
            loss = out.loss.item()
            total_loss   += loss * enc["input_ids"].shape[1]
            total_tokens += enc["input_ids"].shape[1]

    return math.exp(total_loss / total_tokens)


print("\n▸ Computing validation perplexity (100 samples)…")
try:
    ppl = compute_perplexity(DATA_DIR / "val.json")
    print(f"  Perplexity: {ppl:.2f}  (lower is better; good medical models ~5-15)")
except Exception as e:
    print(f"  Skipped: {e}")


# ── generate answer ───────────────────────────────────────────────────────────
def generate(instruction: str) -> str:
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt",
                       truncation=True, max_length=MAX_LENGTH)
    inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens  = MAX_NEW_TOKENS,
            temperature     = TEMPERATURE,
            top_p           = TOP_P,
            do_sample       = True,
            pad_token_id    = tokenizer.eos_token_id,
            eos_token_id    = tokenizer.eos_token_id,
        )

    # Strip the prompt from output
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ── built-in test cases ───────────────────────────────────────────────────────
test_cases = [
    (
        "CBC Report: Haemoglobin 9.2 g/dL (normal 13.5-17.5), "
        "WBC 13,500 /μL (normal 4,500-11,000), Platelets 420,000 /μL (normal 150-400k). "
        "What do these results indicate and what should the patient do?",
    ),
    (
        "Lipid Panel: Total Cholesterol 248 mg/dL (normal <200), "
        "LDL 162 mg/dL (normal <100), HDL 32 mg/dL (normal >40), "
        "Triglycerides 310 mg/dL (normal <150). "
        "Analyse this lipid profile and recommend treatment.",
    ),
    (
        "Liver Function Test: ALT 85 U/L (normal 7-56), "
        "AST 72 U/L (normal 10-40), ALP 145 U/L (normal 44-147), "
        "Bilirubin Total 2.1 mg/dL (normal 0.1-1.2). "
        "What do elevated liver enzymes suggest?",
    ),
]

print("\n▸ Running test cases…\n")
print("=" * 70)

for i, (q,) in enumerate(test_cases, 1):
    print(f"\n[Test {i}]")
    print(f"Q: {q[:120]}…")
    print(f"\nA: ", end="", flush=True)
    ans = generate(q)
    print(ans[:400])
    print("-" * 70)

# ── interactive mode ──────────────────────────────────────────────────────────
print("\n▸ Interactive mode — type a medical question (or 'quit' to exit)\n")
while True:
    try:
        q = input("Your question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        print("\nAnalysing…")
        ans = generate(q)
        print(f"\nAnswer:\n{ans}\n")
        print("-" * 70)
    except KeyboardInterrupt:
        break

print("\n✔ Evaluation complete")
print("▸ Next step: streamlit run 4_medscan_local.py")
