"""
Usage:
  python llama_finetuned_generator.py train
  python llama_finetuned_generator.py generate
"""

import argparse
import json
import math
import os
import random
import re
from datetime import datetime

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Data
TRAIN_JSONL = "data/processed/train.jsonl"
VAL_JSONL = "data/processed/val.jsonl"      # "" to disable
TEST_JSONL = "data/processed/test.jsonl"    # for dataset example

# Base model + output dirs
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MODEL_DIR = os.path.join("models", "tinyllama-news")  # model saved here
GEN_OUT_DIR = os.path.join("models", "outputs")       # generations saved here as .txt

# Training 
SEED = 42
MAX_SEQ_LEN = 1024
EPOCHS = 1.0
BATCH_SIZE = 1
GRAD_ACCUM = 16
LR = 2e-5
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
SAVE_STEPS = 100
EVAL_STEPS = 100

# Memory savers
USE_GRAD_CHECKPOINTING = True
SET_ALLOC_CONF = True
USE_8BIT_OPTIMIZER = True    # requires: pip install bitsandbytes

# Generation
PREMADE_PROMPT = "Write a news article about the current state of the gaming industry."
GEN_TEMPERATURE = 0.8
GEN_TOP_P = 0.92
GEN_REPETITION_PENALTY = 1.08

# Generation control
GEN_CHUNK_NEW_TOKENS = 500        # per generation chunk
GEN_MAX_TOTAL_NEW_TOKENS = 2200   # total cap across continuation loops
GEN_MIN_NEW_TOKENS = 250          # reduces premature short stops

END_MARKER = "### END"            # required terminator

# If the article ends without sentence punctuation, we treat it as incomplete
REQUIRE_SENTENCE_END = True


# Prompt Builders

def _common_structure_instruction():
    # Strong structure guidance improves completion & reduces drift.
    return (
        "Structure the article EXACTLY as follows:\n"
        "1) Headline\n"
        "2) Lead paragraph (2-3 sentences)\n"
        "3) Body (2 paragraphs)\n"
        "4) Final section titled 'What to Watch Next' (1 short paragraph)\n"
    )

def build_generation_prompt_from_user(user_prompt):
    return (
        "### METADATA\n"
        + json.dumps({"source": "USER", "title": "USER PROMPT", "source_url": None}, ensure_ascii=False)
        + "\n### INSTRUCTION\n"
        + "Write a gaming news article based on the brief below. "
          "Avoid inventing specific facts; if unsure, be cautious.\n"
        + _common_structure_instruction()
        + f"The article MUST end with a final line containing exactly: {END_MARKER}\n"
        + "### BRIEF\n"
        + user_prompt.strip()
        + "\n### ARTICLE\n"
    )

def extract_title_from_training_text(training_text):
    if not training_text:
        return ""
    m = re.search(r"### METADATA\s*(\{.*?\})\s*###", training_text, flags=re.DOTALL)
    if m:
        blob = m.group(1).strip()
        try:
            meta = json.loads(blob)
            t = (meta.get("title") or "").strip()
            if t:
                return t
        except Exception:
            pass
    m2 = re.search(r"Write a gaming news article with the title:\s*(.+)", training_text)
    if m2:
        return m2.group(1).strip()
    return ""

def build_generation_prompt_from_title(title):
    title = (title or "").strip() or "Gaming news update"
    return (
        "### METADATA\n"
        + json.dumps({"source": "DATASET", "title": title, "source_url": None}, ensure_ascii=False)
        + "\n### INSTRUCTION\n"
        + "Write a gaming news article using the title above. "
          "Avoid inventing specific facts; if unsure, be cautious.\n"
        + _common_structure_instruction()
        + f"The article MUST end with a final line containing exactly: {END_MARKER}\n"
        + "### ARTICLE\n"
    )


# GPU Utils to pick device and dtype

def pick_device():
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def pick_dtype(device):
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


# ============================================================
# DATA UTILS
# ============================================================

def read_random_text_from_jsonl(jsonl_path, seed=42):
    rnd = random.Random(seed)
    lines = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    if not lines:
        return ""
    obj = json.loads(rnd.choice(lines))
    return obj.get("text", "") or ""


# ============================================================
# TRAIN
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def train():
    ensure_dir("models")
    ensure_dir(MODEL_DIR)

    if SET_ALLOC_CONF:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    set_seed(SEED)
    device = pick_device()
    dtype = pick_dtype(device)

    data_files = {"train": TRAIN_JSONL}
    if VAL_JSONL:
        data_files["validation"] = VAL_JSONL

    ds = load_dataset("json", data_files=data_files)

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tokenize_fn(batch):
        return tok(batch["text"], truncation=True, max_length=MAX_SEQ_LEN)

    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=ds["train"].column_names)
    has_val = "validation" in tokenized

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)

    if USE_GRAD_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    targs_kwargs = dict(
        output_dir=MODEL_DIR,
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        report_to="none",
        fp16=(device.type == "cuda" and dtype == torch.float16),
        bf16=(device.type == "cuda" and dtype == torch.bfloat16),
        eval_strategy=("steps" if has_val else "no"),
    )
    if has_val:
        targs_kwargs["eval_steps"] = EVAL_STEPS

    if USE_8BIT_OPTIMIZER:
        targs_kwargs["optim"] = "paged_adamw_8bit"

    targs = TrainingArguments(**targs_kwargs)

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized.get("validation"),
        data_collator=collator,
        tokenizer=tok,
    )

    trainer.train()

    trainer.model.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)

    if has_val:
        metrics = trainer.evaluate()
        loss = metrics.get("eval_loss")
        if loss is not None:
            ppl = math.exp(min(20.0, loss))
            print(f"[eval] loss={loss:.4f} ppl={ppl:.2f}")

    print(f"[train] saved model -> {MODEL_DIR}")


# Generation

def load_model_and_tokenizer(model_dir):
    device = pick_device()
    dtype = pick_dtype(device)

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype).to(device)
    model.eval()
    return model, tok, device

def extract_article_text(full_text):
    marker = "### ARTICLE\n"
    idx = full_text.rfind(marker)
    article = full_text[idx + len(marker):] if idx != -1 else full_text

    # Remove continuation scaffolding if present
    article = article.replace("### CONTINUE", "").replace("### ARTICLE CONTINUATION", "")

    # Trim at END marker if present
    end_idx = article.find(END_MARKER)
    if end_idx != -1:
        article = article[:end_idx].rstrip()

    # Strip lingering marker text
    article = article.replace(END_MARKER, "").strip()
    return article

def is_incomplete(article_text):
    if not article_text or len(article_text.split()) < 80:
        return True
    if REQUIRE_SENTENCE_END and not article_text.strip().endswith((".", "!", "?", "…")):
        return True
    return False

@torch.no_grad()
def generate_until_complete(model, tok, device, base_prompt):
    """
    Keeps generating until END_MARKER appears or token cap is hit.
    If not finished after a chunk, we append a strong continuation nudge.
    """
    total_new = 0
    current_text = base_prompt

    continue_nudge = (
        "\n\n### CONTINUE\n"
        "You stopped mid-article.\n"
        "Continue EXACTLY where you left off.\n"
        "DO NOT repeat previous content.\n"
        "DO NOT restart.\n"
        "Finish the final section and conclude cleanly.\n"
        f"End with a final line containing exactly: {END_MARKER}\n"
        "### ARTICLE CONTINUATION\n"
    )

    while True:
        inputs = tok(current_text, return_tensors="pt").to(device)

        remaining = GEN_MAX_TOTAL_NEW_TOKENS - total_new
        if remaining <= 0:
            return current_text, False

        out_ids = model.generate(
            **inputs,
            max_new_tokens=min(GEN_CHUNK_NEW_TOKENS, remaining),
            min_new_tokens=min(GEN_MIN_NEW_TOKENS, GEN_CHUNK_NEW_TOKENS, remaining),
            do_sample=True,
            temperature=GEN_TEMPERATURE,
            top_p=GEN_TOP_P,
            repetition_penalty=GEN_REPETITION_PENALTY,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )

        decoded = tok.decode(out_ids[0], skip_special_tokens=True)

        # Approx number of new tokens added
        new_tokens = int(out_ids.shape[-1]) - int(inputs["input_ids"].shape[-1])
        if new_tokens < 0:
            new_tokens = 0
        total_new += new_tokens

        current_text = decoded

        if END_MARKER in current_text:
            return current_text, True

        current_text = current_text.rstrip() + continue_nudge

def save_generation_txt(article_text, meta_tag):
    ensure_dir(GEN_OUT_DIR)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", meta_tag)[:60]
    out_path = os.path.join(GEN_OUT_DIR, f"{ts}_{safe_tag}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(article_text.strip() + "\n")
    print(f"[saved] {out_path}")

def choose_generation_mode():
    print("\nChoose generation mode:")
    print("  1) User prompt (interactive)")
    print("  2) Premade prompt (type 'q' to quit)")
    print("  3) Dataset example (sample from test set)")
    while True:
        choice = input("> ").strip().lower()
        if choice in ("1", "2", "3"):
            return choice
        print("Please enter 1, 2, or 3.")

def generate():
    if not os.path.isdir(MODEL_DIR):
        print(f"[error] Model directory not found: {MODEL_DIR}")
        print("Run training first: python llama_finetuned_generator.py train")
        return

    model, tok, device = load_model_and_tokenizer(MODEL_DIR)

    choice = choose_generation_mode()

    # Interactive User Prompt (Chat-like)
    if choice == "1":
        print("\nEnter prompt (blank to quit).")
        while True:
            user_prompt = input("Prompt: ").strip()
            if not user_prompt:
                break

            prompt = build_generation_prompt_from_user(user_prompt)
            full, completed = generate_until_complete(model, tok, device, prompt)
            article = extract_article_text(full)

            # Safety: if article still looks incomplete, try one more continuation pass
            if is_incomplete(article) and not completed:
                full2, _ = generate_until_complete(model, tok, device, full + "\n" + "Finish the last sentence and end with ### END.\n")
                article2 = extract_article_text(full2)
                if len(article2) > len(article):
                    article = article2

            print(article)

            save_generation_txt(article, meta_tag="user_prompt")
        return

    # Premade prompt / single prompt loop
    if choice == "2":
        print("\nPremade prompt mode. Type 'q' to quit.")
        while True:
            s = input("Run premade prompt? (enter/q)> ").strip().lower()
            if s == "q":
                return

            prompt = build_generation_prompt_from_user(PREMADE_PROMPT)
            full, completed = generate_until_complete(model, tok, device, prompt)
            article = extract_article_text(full)

            if is_incomplete(article) and not completed:
                full2, _ = generate_until_complete(model, tok, device, full + "\n" + "Finish the last sentence and end with ### END.\n")
                article2 = extract_article_text(full2)
                if len(article2) > len(article):
                    article = article2
                    
            print(article)

            save_generation_txt(article, meta_tag="premade_prompt")

    # Dataset example
    if choice == "3":
        if not os.path.isfile(TEST_JSONL):
            print(f"test_jsonl not found: {TEST_JSONL}")
            return

        training_text = read_random_text_from_jsonl(TEST_JSONL, seed=SEED)
        title = extract_title_from_training_text(training_text) or "dataset_sample"
        prompt = build_generation_prompt_from_title(title)

        full, completed = generate_until_complete(model, tok, device, prompt)
        article = extract_article_text(full)

        if is_incomplete(article) and not completed:
            full2, _ = generate_until_complete(model, tok, device, full + "\n" + "Finish the last sentence and end with ### END.\n")
            article2 = extract_article_text(full2)
            if len(article2) > len(article):
                article = article2

        print(f"\n[dataset-sample] title: {title}\n")
        print(article)

        save_generation_txt(article, meta_tag=f"dataset_{title}")
        return

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "generate"], help="Run training or generation.")
    args = p.parse_args()

    if args.mode == "train":
        train()
    else:
        generate()

if __name__ == "__main__":
    main()
