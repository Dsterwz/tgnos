"""Обучение небольшого авторегрессионного декодера."""
import argparse
import csv
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "lab02/artifacts/bpe.json"
CORPUS = HERE / "corpus.txt"
URL = ("https://raw.githubusercontent.com/nevmenandr/"
       "word2vec-russian-novels/master/books_before/WarAndPeace.txt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WIDTH, HEADS, LAYERS, CONTEXT = 128, 4, 4, 128
PROMPT = "князь андрей"
SEED = 42


@lru_cache(maxsize=100000)
def tokenize(word):
    parts = list(word) + ["</w>"]
    while len(parts) > 1:
        pairs = list(zip(parts, parts[1:]))
        rank = min(ranks.get(pair, float("inf")) for pair in pairs)
        if rank == float("inf"):
            break
        # Заменяем все непересекающиеся вхождения выбранной пары.
        result = []
        i = 0
        while i < len(parts):
            if i < len(pairs) and ranks.get(pairs[i]) == rank:
                result.append(parts[i] + parts[i + 1])
                i += 2
            else:
                result.append(parts[i])
                i += 1
        parts = result
    return tuple(parts)
