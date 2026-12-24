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


def prepare(bpe_path):
    global ranks, vocab, token_ids
    merges = json.loads(bpe_path.read_text(encoding="utf-8"))["merges"]
    ranks = {tuple(pair): i for i, pair in enumerate(merges)}
    tokenize.cache_clear()
    if not CORPUS.exists():
        urlretrieve(URL, CORPUS)
    text = CORPUS.read_text(encoding="utf-8").lower().replace("ё", "е")
    words = re.findall(r"[а-я]+(?:-[а-я]+)*", text)
    split = len(words) * 9 // 10
    alphabet = set("абвгдежзийклмнопрстуфхцчшщъыьэюя-")
    vocab = sorted(alphabet | {"</w>"} | {a + b for a, b in merges})
    token_ids = {token: i for i, token in enumerate(vocab)}
    return tuple(
        torch.tensor([token_ids[t] for w in part for t in tokenize(w)],
                     device=DEVICE)
        for part in (words[:split], words[split:])
    )


def attention(x, qkv):
    batch, length, width = x.shape
    depth = width // HEADS
    q, k, v = qkv(x).view(batch, length, 3, HEADS, depth).permute(2, 0, 3, 1, 4)
    scores = q @ k.transpose(-2, -1) / depth ** 0.5
    future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
    # После softmax будущие позиции получат нулевой вес.
    weights = F.softmax(scores.masked_fill(future, -torch.inf), dim=-1)
    return (weights @ v).transpose(1, 2).reshape(batch, length, width)


class Decoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.token = nn.Embedding(size, WIDTH)
        self.position = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.LayerNorm(WIDTH),
                "qkv": nn.Linear(WIDTH, WIDTH * 3),
                "out": nn.Linear(WIDTH, WIDTH),
                "norm2": nn.LayerNorm(WIDTH),
                "ff": nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(),
                                    nn.Linear(4 * WIDTH, WIDTH)),
            }) for _ in range(LAYERS)
        ])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, size))

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        for block in self.blocks:
            x = x + block.out(attention(block.norm1(x), block.qkv))
            x = x + block.ff(block.norm2(x))
        return self.head(x)


@torch.no_grad()
def generate(prompt, max_new_tokens, temperature=1.0, top_p=None):
    prefix = [token_ids[t] for word in prompt.split() for t in tokenize(word)]
    ids = prefix.copy()
    for _ in range(max_new_tokens):
        context = torch.tensor([ids[-CONTEXT:]], device=DEVICE)
        logits = model(context)[0, -1]
        if temperature == 0:
            choice = logits.argmax()
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            if top_p is not None:
                values, order = probs.sort(descending=True)
                # Оставляем и токен, на котором сумма впервые достигает p.
                values[values.cumsum(0) - values >= top_p] = 0
                probs = torch.zeros_like(probs).scatter(0, order, values)
            choice = torch.multinomial(probs, 1)
        ids.append(choice.item())
    text = "".join(vocab[i] for i in ids).replace("</w>", " ").strip()
    return text, ids[len(prefix):]


def loop_start(ids):
    seen = set()
    for start in range(len(ids) - 3):
        group = tuple(ids[start:start + 4])
        if group in seen:
            return start
        seen.add(group)
    return None


def windows(stream, batch):
    starts = torch.randint(len(stream) - CONTEXT, (batch, 1), device=DEVICE)
    return stream[starts + torch.arange(CONTEXT + 1, device=DEVICE)]


def train(stream, validation, steps, batch, interval, checkpoints):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    fixed = windows(validation, 20)
    curve, samples, losses = [], [], []
    for step in range(steps + 1):
        data = windows(stream, batch)
        with torch.set_grad_enabled(step > 0):
            logits = model(data[:, :-1])
            loss = F.cross_entropy(logits.transpose(1, 2), data[:, 1:])
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        if step % interval == 0:
            with torch.no_grad():
                scores = model(fixed[:, :-1])
                val = F.cross_entropy(scores.transpose(1, 2), fixed[:, 1:])
            curve.append((step, sum(losses) / len(losses), val.item()))
            print(curve[-1], flush=True)
            losses.clear()
        if step in checkpoints:
            text, _ = generate(PROMPT, 60, 0.8)
            samples.append(dict(step=step, text=text))
    return curve, samples
