"""Поиск по материалам курса и проверка ответов."""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lab02.run import count_tokens, cos, mean_pool, search as nearest

ART = HERE / "artifacts"
MODEL = "Qwen/Qwen3-0.6B"
ENCODER = "intfloat/multilingual-e5-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"


def load(name):
    path = HERE / "data" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urlretrieve(URL + name, path)
    return json.loads(path.read_text(encoding="utf-8"))
