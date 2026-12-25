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
                # Соединение ещё не установлено.
                time.sleep(0.5)
                continue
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--server", default=os.getenv("LAB_SERVER", "llama-server"))
    args = parser.parse_args()
    ART.mkdir(exist_ok=True)
    questions = load("questions.json")
    by_id = {q["id"]: q for q in questions}
    if args.fast:
        report = json.loads(METRICS.read_text(encoding="utf-8"))
    else:
        if not shutil.which(args.server):
            parser.error("Укажите путь к llama-server через --server")
        version = subprocess.run([args.server, "--version"], capture_output=True,
                                 text=True, check=True)
        report = dict(model=MODEL, encoder=ENCODER, k=5, ctx_size=4096,
                      server=(version.stdout + version.stderr).strip(),
                      n_questions=len(questions), variants={})
        tok = AutoTokenizer.from_pretrained(MODEL)
        chunks = split_documents(load("corpus.json")["documents"])
        results = retrieve(chunks, questions)["questions"]
        pending = JOURNAL.with_suffix(".tmp")
        with pending.open("w", encoding="utf-8") as journal:
            for variant in VARIANTS:
                path = HERE / "models" / f"qwen3-0.6b-{variant}.gguf"
                child = start_server(args.server, path)
                try:
                    process = psutil.Process(child.pid)
                    peak = 0
                    for i, result in enumerate([results[0]] + results):
                        q = by_id[result["id"]]
                        docs = [chunks[j] for j in result["top"]]
                        message = prompt(tok, q["question"], docs)
                        started = datetime.now().astimezone().isoformat()
                        raw, first, total, rss = complete(message, process)
                        peak = max(peak, rss)
                        answer, source = parse(raw)
                        row = dict(variant=variant, id=q["id"], warmup=i == 0,
                                   started=started, top=result["top"],
                                   scores=result["scores"], ttft_sec=first,
                                   total_sec=total, raw=raw, answer=answer,
                                   source=source, prompt_tokens=count_tokens(message, tok),
                                   output_tokens=count_tokens(raw, tok))
                        print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
                    report["variants"][variant] = dict(
                        file=path.name, file_bytes=path.stat().st_size, rss_bytes=peak
                    )
                    print(variant, peak, flush=True)
                finally:
                    child.terminate()
                    child.wait()
        pending.replace(JOURNAL)
    rows = [json.loads(line) for line in JOURNAL.read_text(encoding="utf-8").splitlines()]
    for variant in VARIANTS:
        group = [row for row in rows if row["variant"] == variant]
        report["variants"][variant].update(summarize(group, by_id))
    METRICS.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
