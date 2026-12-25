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


def split_documents(documents):
    chunks = []
    for doc in documents:
        heading = ""
        current = None
        for block in re.split(r"\n\s*\n", doc["text"].strip()):
            block = block.strip()
            if block.startswith("#"):
                heading = block.lstrip("# ").strip()
                current = None
            elif block:
                if current and len(current["text"].split()) + len(block.split()) <= 120:
                    current["text"] += "\n\n" + block
                else:
                    current = dict(id=len(chunks), doc=doc["doc"],
                                   heading=heading, text=block)
                    chunks.append(current)
    return chunks


@torch.no_grad()
def embed(texts):
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    encoder = AutoModel.from_pretrained(ENCODER).to(DEVICE).eval()
    vectors = []
    for i in range(0, len(texts), 8):
        batch = tokenizer(texts[i:i + 8], padding=True, truncation=True,
                          max_length=512, return_tensors="pt").to(DEVICE)
        hidden = encoder(**batch).last_hidden_state
        vectors.extend(mean_pool(h, mask)
                       for h, mask in zip(hidden, batch.attention_mask))
    return vectors


def retrieve(chunks, questions, k=5):
    passages = [f"passage: {c['heading']}\n{c['text']}" for c in chunks]
    vectors = embed(passages + ["query: " + q["question"] for q in questions])
    index = vectors[:len(chunks)]
    rows, hits = [], []
    for q, vector in zip(questions, vectors[len(chunks):]):
        top = nearest(vector, index, k)
        scores = [cos(vector, index[i]) for i in top]
        hit = None
        if q["answerable"]:
            phrase = " ".join(q["evidence"].split())
            hit = any(phrase in " ".join(chunks[i]["text"].split()) for i in top)
            hits.append(hit)
        rows.append(dict(id=q["id"], top=top, scores=scores, hit=hit))
    return dict(encoder=ENCODER, k=k, questions=rows,
                hit_rate=sum(hits) / max(1, len(hits)))


def parse(raw):
    match = re.search(r"\{.*?\}", raw, re.S)
    if not match:
        return None, None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None, None
    value = data.get("answer")
    if type(value) not in (str, int, float) or not str(value).strip():
        return None, None
    source = data.get("source")
    return str(value).strip(), source if type(source) is int else None


def normalize(answer):
    return "".join(c for c in (answer or "").lower().replace("ё", "е")
                   if c.isalnum())


def prompt(tok, question, fragments):
    system = ("Ответь на вопрос по материалам курса. Ответ короткий, "
              "сохрани единицы измерения и порядок величины. Выведи одну строку JSON "
              '{"answer":"ответ","source":null}. Если точных сведений нет, '
              'верни {"answer":"нет данных","source":null}. ')
    if fragments:
        system += ("Используй только фрагменты ниже. Скопируй ответ дословно. "
                   "В source укажи номер фрагмента с ответом.")
    else:
        system += "Поле source всегда null."
    context = "".join(f"[{i}] {c['heading']}\n{c['text']}\n\n"
                      for i, c in enumerate(fragments, 1))
    messages = [dict(role="system", content=system),
                dict(role="user", content=context + "Вопрос: " + question)]
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=True,
                                   enable_thinking=False)


@torch.inference_mode()
def ask(model, tok, question, fragments):
    start = time.perf_counter()
    message = prompt(tok, question, fragments)
    length = count_tokens(message, tok)
    inputs = tok(message, add_special_tokens=False,
                 return_tensors="pt").to(DEVICE)
    ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    raw = tok.decode(ids[0, length:], skip_special_tokens=True)
    return raw, length, time.perf_counter() - start


def outcome(q, answer):
    value = normalize(answer)
    if "нетданных" in value:
        return "refusal_wrong" if q["answerable"] else "refusal_correct"
    if q["answerable"] and any(normalize(a) in value for a in q["answers"]):
        return "correct"
    return "fabricated"


def verify(model, tok, question, fragments, answer, source):
    first = normalize(answer)
    if not answer or "нетданных" in first:
        return "", "", 0, 0
    if not source or not 1 <= source <= len(fragments):
        return "нет", "", 0, 0
    raw, tokens, seconds = ask(model, tok, question, [fragments[source - 1]])
    second = normalize(parse(raw)[0])
    agrees = (first and second and "нетданных" not in second
              and (first in second or second in first))
    return "да" if agrees else "нет", raw, tokens, seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    fast = parser.parse_args().fast
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ART.mkdir(exist_ok=True)
    questions = load("questions.json")[:10 if fast else None]
    chunks = split_documents(load("corpus.json")["documents"])
    retrieval = retrieve(chunks, questions)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32
    ).to(DEVICE).eval()
    rows = []
    costs = {key: [] for key in ("no_search", "rag", "rag_verified")}
    for q, result in zip(questions, retrieval["questions"]):
        fragments = [chunks[i] for i in result["top"]]
        text = q["question"]
        raw0, n0, t0 = ask(model, tok, text, [])
        raw, n, t = ask(model, tok, text, fragments)
        answer, source = parse(raw)
        verdict, check, extra, delay = verify(
            model, tok, text, fragments, answer, source
        )
        costs["no_search"].append((n0, t0))
        costs["rag"].append((n, t))
        costs["rag_verified"].append((n + extra, t + delay))
        rows.append(dict(id=q["id"], answerable=int(q["answerable"]),
                         no_search=parse(raw0)[0], rag=answer, rag_source=source,
                         verdict=verdict, raw_no_search=raw0, raw_rag=raw,
                         raw_verifier=check,
                         rag_verified="нет данных" if verdict == "нет" else answer))
        print(q["id"], answer, verdict, flush=True)

    total = len(rows)
    known = sum(row["answerable"] for row in rows)
    modes = {}
    for mode, times in costs.items():
        results = [outcome(q, row[mode]) for q, row in zip(questions, rows)]
        modes[mode] = dict(
            correct=results.count("correct") / known,
            fabricated=results.count("fabricated") / total,
            refusal_correct=results.count("refusal_correct") / (total - known),
            refusal_wrong=results.count("refusal_wrong") / known,
            invalid=sum(not row[mode] for row in rows),
            prompt_tokens=sum(n for n, t in times) / total,
            sec_per_question=sum(t for n, t in times) / total,
        )
    checks = [(r["verdict"] == "нет", outcome(q, r["rag"]) == "fabricated")
              for q, r in zip(questions, rows) if r["verdict"]]
    flagged = sum(flag for flag, bad in checks)
    errors = sum(bad for flag, bad in checks)
    caught = sum(flag and bad for flag, bad in checks)
    verifier = dict(checked=len(checks), flagged=flagged,
                    precision=caught / max(1, flagged), recall=caught / max(1, errors))
    report = dict(model=MODEL, encoder=ENCODER, k=5, fast=fast, device=DEVICE,
                  n_questions=total, n_chunks=len(chunks), n_unanswerable=total-known,
                  modes=modes, verifier=verifier)
    with (ART / "answers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, value in [("chunks", chunks), ("retrieval", retrieval), ("metrics", report)]:
        (ART / f"{name}.json").write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

