"""Сравнение вариантов GGUF по журналу запросов."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import psutil
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lab05.run import (ENCODER, MODEL, AutoTokenizer, count_tokens, load,
                       normalize, outcome, parse, prompt, retrieve,
                       split_documents)

ART = HERE / "artifacts"
JOURNAL = ART / "requests.jsonl"
METRICS = ART / "metrics.json"
VARIANTS = ("bf16", "q8_0", "q4_k_m")
HOST = "http://127.0.0.1:8090"


def start_server(server, path):
    if not shutil.which(server):
        raise FileNotFoundError(f"Не найден llama-server: {server}")
    if not path.is_file():
        raise FileNotFoundError(f"Нет весов: {path}")
    process = subprocess.Popen(
        [server, "--model", str(path), "--port", "8090", "--ctx-size", "4096",
         "--parallel", "1", "--cache-ram", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError("Сервер завершился при запуске")
            try:
                if requests.get(HOST + "/health", timeout=1).status_code == 200:
                    return process
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError("Сервер не готов")
    except BaseException:
        process.terminate()
        process.wait()
        raise


def complete(message, process):
    payload = dict(prompt=message, n_predict=64, temperature=0,
                   stream=True, cache_prompt=False)
    rss = process.memory_info().rss
    parts = []
    first = None
    start = time.perf_counter()
    with requests.post(HOST + "/completion", json=payload, stream=True,
                       timeout=180) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            piece = json.loads(data).get("content", "")
            if piece and first is None:
                first = time.perf_counter() - start
            parts.append(piece)
            rss = max(rss, process.memory_info().rss)
    if first is None:
        raise ValueError("Сервер не вернул текст")
    return "".join(parts), first, time.perf_counter() - start, rss


def summarize(rows, questions):
    samples = [row for row in rows if not row["warmup"]]
    times = sorted(row["total_sec"] for row in samples)
    first = [row["ttft_sec"] for row in samples]
    tokens = sum(row["output_tokens"] for row in samples)
    results = [outcome(questions[row["id"]], row["answer"]) for row in samples]
    n = len(samples)
    known = sum(questions[row["id"]]["answerable"] for row in samples)
    return dict(
        n_requests=n, ttft_mean=mean(first), total_mean=mean(times),
        total_p95=times[math.ceil(0.95 * n) - 1],
        tokens_per_second=tokens / (sum(times) - sum(first)),
        prompt_tokens_mean=mean(row["prompt_tokens"] for row in samples),
        output_tokens_total=tokens,
        refusal_rate=sum("нетданных" in normalize(r["answer"]) for r in samples) / n,
        correct=results.count("correct") / known,
        fabricated=results.count("fabricated") / n,
        refusal_correct=results.count("refusal_correct") / (n - known),
        refusal_wrong=results.count("refusal_wrong") / known,
        invalid=sum(r["answer"] is None for r in samples),
    )
