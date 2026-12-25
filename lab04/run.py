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
