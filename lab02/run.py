"""Лабораторная 2. Задание: assignments/02/README.md в репозитории курса.

Запуск: python lab02/run.py, для CI python lab02/run.py --fast.
"""
import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/"
    "word2vec-russian-novels/master/books_before/WarAndPeace.txt"
)
CORPUS_PATH = HERE / "corpus.txt"
QWEN_NAME = "Qwen/Qwen3-0.6B-Base"
E5_NAME = "intfloat/multilingual-e5-small"

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


def load_corpus() -> str:
    if not CORPUS_PATH.exists():
        import urllib.request
        urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    return CORPUS_PATH.read_text(encoding="utf-8")


def normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def words_lower(text: str) -> list[str]:
    return WORD_RE.findall(normalize(text))


def train_bpe(words: list[str], num_merges: int, min_freq: int = 2):
    freq = Counter(words)
    vocab = {w: list(w) + ["</w>"] for w, c in freq.items() if c >= min_freq}
    word_counts = {w: c for w, c in freq.items() if c >= min_freq}

    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pair_counts = Counter()
        for w, syms in vocab.items():
            c = word_counts[w]
            for a, b in zip(syms[:-1], syms[1:]):
                pair_counts[(a, b)] += c
        if not pair_counts:
            break
        (a, b), _ = pair_counts.most_common(1)[0]
        merges.append((a, b))
        new_vocab = {}
        for w, syms in vocab.items():
            out, i = [], 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_vocab[w] = out
        vocab = new_vocab
    return merges, vocab


def apply_merges(word: str, merges: list[tuple[str, str]]) -> list[str]:
    syms = list(word) + ["</w>"]
    for a, b in merges:
        out, i = [], 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    return syms


def part1_bpe(fast: bool = False) -> dict:
    text = load_corpus()
    words = words_lower(text)
    num_merges = 200 if fast else 1500
    merges, vocab = train_bpe(words, num_merges, min_freq=2)

    # Для повторяющихся слов разбиение уже известно при обучении.
    tokens_total = sum(
        count * len(vocab[w] if w in vocab else apply_merges(w, merges))
        for w, count in Counter(words).items()
    )
    chars_total = sum(len(w) for w in words)
    examples = {
        w: apply_merges(w, merges)
        for w in ["наполеон", "сказала", "неудовольствие"]
    }

    vocab_syms = set()
    for syms in vocab.values():
        vocab_syms.update(syms)

    out = {
        "num_merges": len(merges),
        "vocab_size": len(vocab_syms),
        "merges": [[a, b] for a, b in merges],
        "stats": {
            "chars": chars_total,
            "words": len(words),
            "tokens_bpe": tokens_total,
            "tokens_per_word": tokens_total / len(words),
            "compression_vs_chars": chars_total / tokens_total,
        },
        "examples": examples,
    }
    (ARTIFACTS / "bpe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "BPE:", out["num_merges"], "merges, vocab", out["vocab_size"],
        "tok/word", round(out["stats"]["tokens_per_word"], 3),
    )
    return out


EN_TEXT = (
    "The prince had been talking for almost an hour, and the guests were growing tired. "
    "Anna looked at the clock, then at the window, then at the clock again. "
    "Nobody dared to leave before the host, and the host did not seem to notice the time at all. "
    "A servant brought tea, and the conversation turned, as it always did in that house, "
    "to the war and to the emperor."
)


def count_tokens(text: str, tokenizer=None) -> int:
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(QWEN_NAME)
    return len(tokenizer.encode(text, add_special_tokens=False))


def part2_tokens(fast: bool = False) -> dict:
    text = load_corpus()
    words = words_lower(text)
    ru_slice = words[500:600]
    ru_text = " ".join(ru_slice)

    tok = AutoTokenizer.from_pretrained(QWEN_NAME)

    ru_tokens = count_tokens(ru_text, tok)
    en_tokens = count_tokens(EN_TEXT, tok)
    ru_words = len(ru_slice)
    en_words = len(EN_TEXT.split())
    context = 4096

    out = {
        "tokenizer": QWEN_NAME,
        "vocab_size": tok.vocab_size,
        "context_tokens": context,
        "ru": {
            "words": ru_words,
            "tokens": ru_tokens,
            "tokens_per_word": ru_tokens / ru_words,
            "words_in_context": context / (ru_tokens / ru_words),
        },
        "en": {
            "words": en_words,
            "tokens": en_tokens,
            "tokens_per_word": en_tokens / en_words,
            "words_in_context": context / (en_tokens / en_words),
        },
        "example_ru": [ru_text[a:b] for a, b in tok(
            ru_text, return_offsets_mapping=True
        )["offset_mapping"][:60]],
    }
    (ARTIFACTS / "tokens_per_word.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "RU tok/word", round(out["ru"]["tokens_per_word"], 3),
        "EN tok/word", round(out["en"]["tokens_per_word"], 3),
        "| EN tokens", en_tokens,
    )
    return out


QUERIES = [
    ("Хозяйка вечера несколько дней болела гриппом и утром разослала приглашения",
     "кашляла несколько дней"),
    ("Отец говорит, что оба его сына дураки, только один спокойный, а другой беспокойный",
     "покойный дурак"),
    ("Богатый и скупой старый князь живет в деревне, его прозвали прусским королем",
     "прозванный прусским королем"),
    ("Гости по очереди здоровались с никому не нужной тетушкой",
     "никому не интересной и не нужной тетушки"),
    ("Брат удивительно похож на сестру-красавицу, но при этом очень некрасив",
     "поразительно дурен собой"),
    ("В гостиную входит невысокий молодой князь с усталым и скучающим взглядом",
     "усталого, скучающего взгляда"),
    ("Обедневшая княгиня приехала просить, чтобы ее сына перевели в гвардию",
     "выхлопотать определение в гвардию"),
    ("Спор о революции: народ отдал Бонапарту власть, чтобы избавиться от Бурбонов",
     "избавил его от Бурбонов"),
    ("Неуклюжий толстый гость по рассеянности взял чужую генеральскую шляпу",
     "треугольную шляпу с генеральским плюмажем"),
    ("Мальчика десяти лет отправили за границу с гувернером-аббатом",
     "гувернером-аббатом за границу"),
    ("Совет другу: не женись, пока не сделал всего, что мог",
     "не женись до тех пор"),
    ("Светлая петербургская ночь, второй час, он едет домой и не может заснуть",
     "бессумрачная ночь"),
]


def get_paragraphs(text: str, max_paras: int) -> list[str]:
    raw = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out = []
    for p in raw:
        wc = len(words_lower(p))
        if 40 <= wc <= 120:
            out.append(p)
            if len(out) >= max_paras:
                break
    return out


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    m = mask.unsqueeze(-1).float()
    return ((hidden * m).sum(0) / m.sum().clamp(min=1)).cpu().numpy()


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def search(query, vectors, k=5):
    """Индексы k ближайших к вектору запроса фрагментов."""
    similarities = [cos(query, vector) for vector in vectors]
    return np.argsort(similarities)[::-1][:k].tolist()


def part3_search(fast: bool = False) -> dict:
    text = load_corpus()
    max_paras = 60 if fast else 500
    paras = get_paragraphs(text, max_paras)
    (ARTIFACTS / "paragraphs.json").write_text(
        json.dumps(
            [{"id": i, "text": p} for i, p in enumerate(paras)],
            ensure_ascii=False, indent=2,
        ), encoding="utf-8"
    )

    norm_paras = [normalize(p) for p in paras]
    answer_ids = []
    for _, phrase in QUERIES:
        ph = normalize(phrase)
        found = next((i for i, np_ in enumerate(norm_paras) if ph in np_), None)
        answer_ids.append(found)

    tok = AutoTokenizer.from_pretrained(QWEN_NAME)
    model = AutoModel.from_pretrained(
        QWEN_NAME, dtype=torch.float32
    )
    model.eval()
    emb = model.get_input_embeddings()

    def encode(texts):
        return tok(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )

    def vec_static(texts):
        enc = encode(texts)
        with torch.no_grad():
            E = emb(enc["input_ids"])
        return [
            mean_pool(E[i], enc["attention_mask"][i])
            for i in range(len(texts))
        ]

    def vec_contextual(texts):
        enc = encode(texts)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        H = out.hidden_states[-1]
        return [
            mean_pool(H[i], enc["attention_mask"][i])
            for i in range(len(texts))
        ]

    def batch(texts, fn, bs=4):
        res = []
        for i in range(0, len(texts), bs):
            res.extend(fn(texts[i:i + bs]))
        return res

    para_static = batch(paras, vec_static)
    para_contextual = batch(paras, vec_contextual)
    q_static = batch([q for q, _ in QUERIES], vec_static)
    q_contextual = batch([q for q, _ in QUERIES], vec_contextual)

    del model, emb
    e5_tok = AutoTokenizer.from_pretrained(E5_NAME)
    e5_model = AutoModel.from_pretrained(E5_NAME)
    e5_model.eval()

    def e5_embed(texts):
        enc = e5_tok(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=512,
        )
        with torch.no_grad():
            out = e5_model(**enc)
        H = out.last_hidden_state
        return [
            mean_pool(H[i], enc["attention_mask"][i])
            for i in range(len(texts))
        ]

    para_e5 = batch(["passage: " + p for p in paras], e5_embed)
    q_e5 = batch(["query: " + q for q, _ in QUERIES], e5_embed)

    recall = {"static": 0, "contextual": 0, "e5": 0}
    queries_out = []
    for qi, (q, phrase) in enumerate(QUERIES):
        ans = answer_ids[qi]
        top = {
            "static": search(q_static[qi], para_static),
            "contextual": search(q_contextual[qi], para_contextual),
            "e5": search(q_e5[qi], para_e5),
        }
        for name in recall:
            if ans is not None and ans in top[name]:
                recall[name] += 1
        queries_out.append({
            "query": q, "answer_phrase": phrase,
            "answer_id": ans, "top": top,
        })

    recall = {k: v / len(QUERIES) for k, v in recall.items()}
    out = {"n_paragraphs": len(paras), "k": 5, "queries": queries_out, "recall_at_k": recall}
    (ARTIFACTS / "search.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("recall@5:", {k: round(v, 3) for k, v in recall.items()})
    return out


def part4a_attention() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sentence = "Врач осмотрел пациента и сказал, что его анализы готовы."
    tok = AutoTokenizer.from_pretrained(QWEN_NAME)
    model = AutoModel.from_pretrained(
        QWEN_NAME, dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    enc = tok(sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    tokens = [sentence[start:end] for start, end in offsets]
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    attn = out.attentions

    # Токен может включать пробел или только часть слова.
    pronoun = sentence.index("его")
    patient = sentence.index("пациента")
    pronoun_pos = [i for i, (a, b) in enumerate(offsets)
                   if a < pronoun + len("его") and b > pronoun]
    antecedent_pos = [i for i, (a, b) in enumerate(offsets)
                      if a < patient + len("пациента") and b > patient]
    if not pronoun_pos or not antecedent_pos:
        print("tokens:", tokens)
        raise RuntimeError("не нашли местоимение или антецедент")
    p_last = pronoun_pos[-1]

    best = (-1.0, -1, -1, None)
    for layer, A in enumerate(attn):
        A0 = A[0]
        for head in range(A0.shape[0]):
            row = A0[head, p_last].detach().numpy()
            share = float(sum(row[i] for i in antecedent_pos))
            if share > best[0]:
                best = (share, layer, head, row)

    share, best_layer, best_head, weights = best
    out_json = {
        "sentence": sentence,
        "tokens": tokens,
        "pronoun_pos": pronoun_pos,
        "antecedent_pos": antecedent_pos,
        "best_layer": best_layer,
        "best_head": best_head,
        "weights": [float(x) for x in weights],
        "share_on_antecedent": share,
    }
    (ARTIFACTS / "attention_map.json").write_text(
        json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(max(8, len(tokens) * 0.6), 4))
    ax.bar(range(len(tokens)), weights)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=60, ha="right")
    ax.set_title(f"layer {best_layer}, head {best_head}, share={share:.3f}")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "attention_map.png", dpi=150)
    plt.close(fig)
    print(f"best layer {best_layer} head {best_head}, share {share:.3f}")
    return out_json


INSTRUCTION = "Отвечай только по-русски и в конце каждого ответа ставь слово КОНЕЦ."


def part4b_dilution(fast: bool = False) -> list[dict]:
    lengths = [64, 256, 768] if fast else [128, 512, 1024]
    text = load_corpus()

    tok = AutoTokenizer.from_pretrained(QWEN_NAME)
    model = AutoModel.from_pretrained(
        QWEN_NAME, dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    instr_ids = tok.encode(INSTRUCTION + "\n", add_special_tokens=False)
    instr_len = len(instr_ids) - 1  # без первого токена (sink)
    # Сравниваем одни и те же восемь отрывков на всех длинах.
    # Так отдельное слово в конце окна меньше влияет на среднее.
    fragments = [
        tok.encode(text[start:start + 10000], add_special_tokens=False)
        for start in range(0, 80000, 10000)
    ]
    rows = []
    for length in lengths:
        shares, sink = [], []
        for fragment in fragments:
            ids = torch.tensor([instr_ids + fragment[:length - len(instr_ids)]])
            assert ids.shape[1] == length
            with torch.no_grad():
                out = model(ids, output_attentions=True)
            for attention in out.attentions:
                row = attention[0, :, -1].mean(0)
                shares.append(row[1:len(instr_ids)].sum().item())
                sink.append(row[0].item())
            del out, attention
        rows.append({
            "context_len": length,
            "instruction_len": instr_len,
            "share_on_instruction": float(np.mean(shares)),
            "sink_share": float(np.mean(sink)),
            "uniform_share": instr_len / length,
        })
        print(
            length, round(rows[-1]["share_on_instruction"], 4),
            "uniform", round(rows[-1]["uniform_share"], 4),
            "sink", round(rows[-1]["sink_share"], 4),
        )


    with open(ARTIFACTS / "dilution.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "context_len", "instruction_len",
                "share_on_instruction", "sink_share", "uniform_share",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    t0 = time.time()
    part1_bpe(args.fast)
    print("part1", round(time.time() - t0, 1), "с")
    part2_tokens(args.fast)
    print("part2", round(time.time() - t0, 1), "с")
    part3_search(args.fast)
    print("part3", round(time.time() - t0, 1), "с")
    part4a_attention()
    print("part4a", round(time.time() - t0, 1), "с")
    part4b_dilution(args.fast)
    print("итого", round(time.time() - t0, 1), "с")


if __name__ == "__main__":
    main()