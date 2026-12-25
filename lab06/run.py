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
