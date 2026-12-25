"""Сравнение трёх способов классификации отзывов."""
import argparse
import csv
import json
import os
import random
import re
import time
from pathlib import Path

import psutil
import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
DATASET = "mteb/GeoreviewClassification"
ART = Path(__file__).resolve().parent / "artifacts"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


def reviews(path=None):
    path = path or os.getenv("LAB_DATA")
    return load_from_disk(path) if path else load_dataset(DATASET)


def balanced(split, count):
    rng = random.Random(SEED)
    groups = [[] for _ in range(5)]
    for i, label in enumerate(split["label"]):
        groups[label].append(i)
    indices = [i for group in groups for i in rng.sample(group, count)]
    rng.shuffle(indices)
    return [(split[i]["text"], split[i]["label"] + 1) for i in indices]


def prompt(tokenizer, review, examples=()):
    system = ("Определи оценку автора отзыва от 1 до 5 звёзд. "
              "1 — очень плохо, 5 — отлично. Ответь одной цифрой.")
    messages = [dict(role="system", content=system)]
    for text, rating in examples:
        messages.append(dict(role="user", content=text))
        messages.append(dict(role="assistant", content=str(rating)))
    messages.append(dict(role="user", content=review))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )


def metrics(labels, predictions):
    from sklearn.metrics import f1_score

    scores = f1_score(labels, predictions, labels=[1, 2, 3, 4, 5],
                      average=None, zero_division=0)
    errors = [abs(y - p) for y, p in zip(labels, predictions) if p]
    n = len(labels)
    return dict(accuracy=errors.count(0) / n, f1_macro=float(scores.mean()),
                f1_per_class=dict(enumerate(scores.tolist(), 1)),
                mae_stars=sum(errors) / len(errors) if errors else None,
                invalid=n - len(errors), invalid_rate=1 - len(errors) / n)


def parse_rating(text):
    match = re.search(r"(?<!\d)[1-5](?!\d)", text)
    return int(match.group()) if match else 0


@torch.inference_mode()
def evaluate(model, tok, texts, labels, examples=()):
    start = time.perf_counter()
    process = psutil.Process()
    raw, lengths = [], []
    peak = 0
    for text in texts:
        message = prompt(tok, text, examples)
        batch = tok(message, add_special_tokens=False,
                    return_tensors="pt").to(DEVICE)
        length = batch.input_ids.shape[1]
        lengths.append(length)
        result = model.generate(**batch, do_sample=False, max_new_tokens=3)
        raw.append(tok.decode(result[0, length:], skip_special_tokens=True))
        peak = max(peak, process.memory_info().rss)
    elapsed = time.perf_counter() - start
    predictions = [parse_rating(answer) for answer in raw]
    stats = metrics(labels, predictions)
    stats.update(sec_per_example=elapsed / len(texts), peak_memory_gb=peak / 1e9,
                 prompt_tokens=sum(lengths) / len(texts))
    return predictions, raw, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--data")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = reviews(args.data)
    examples = balanced(data["validation"], 1)
    n = 24 if args.fast else 1000
    test = data["test"][:n]
    labels = [x + 1 for x in test["label"]]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32
    ).to(DEVICE).eval()
    rows = [dict(idx=i, label=y) for i, y in enumerate(labels)]
    modes = {}
    report = dict(model=MODEL, dataset=DATASET, fast=args.fast, device=DEVICE,
                  n_test=n, modes=modes,
                  class_counts={i: labels.count(i) for i in range(1, 6)})
    ART.mkdir(exist_ok=True)
    for mode in ("zero_shot", "few_shot", "adapter"):
        if mode == "adapter":
            if not (ART / "adapter/adapter_config.json").exists():
                report["adapter_missing"] = True
                break
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ART / "adapter").eval()
        pred, raw, modes[mode] = evaluate(
            model, tok, test["text"], labels,
            examples if mode == "few_shot" else (),
        )
        print(mode, modes[mode], flush=True)
        for row, answer, rating in zip(rows, raw, pred):
            row[mode] = rating or ""
            row["raw_" + mode] = answer
    with (ART / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ART / "metrics.json").write_text(json.dumps(report, indent=2), "utf-8")


if __name__ == "__main__":
    main()
