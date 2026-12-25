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
