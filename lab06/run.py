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
