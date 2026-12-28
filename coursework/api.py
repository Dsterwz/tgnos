import math
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints
from typing import Annotated
from model import Annotator, LABELS
from storage import database

app = FastAPI(title="Метка")
model = Annotator()


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]


@app.post("/api/items")
def annotate(message: Message) -> dict:
    """Persist the original decision even after manual correction."""
    start = time.perf_counter()
    result = model.predict(message.text)
    with database() as db:
        result.update(text=message.text, ms=(time.perf_counter()-start)*1000)
        result["id"] = db.execute("""INSERT INTO items
            (text,label,check_label,gap,reason,review,tokens,ms)
            VALUES (:text,:label,:check_label,:gap,:reason,:review,:tokens,:ms)""", result).lastrowid
    return result


@app.put("/api/items/{item_id}")
def correct(item_id: int, label: str) -> dict:
    """Save a human verdict."""
    if label not in LABELS:
        raise HTTPException(422, "Неизвестная метка")
    with database() as db:
        if not db.execute("UPDATE items SET final=? WHERE id=?", (label, item_id)).rowcount:
            raise HTTPException(404, "Запись не найдена")
    return {"final": label}


@app.get("/api/items")
def history() -> dict:
    """List predictions and human labels."""
    with database() as db:
        return dict(labels=LABELS, rows=[dict(r) for r in db.execute("SELECT * FROM items ORDER BY id DESC")])


@app.get("/api/metrics")
def metrics() -> dict:
    """Report nearest-rank p95 and initial automatic abstentions."""
    with database() as db:
        times = list(db.execute("SELECT ms,review,tokens FROM items ORDER BY ms"))
    n = len(times)
    return dict(count=n, mean_ms=sum(r[0] for r in times)/(n or 1),
                p95_ms=times[math.ceil(.95*n)-1][0] if n else 0,
                refusal_rate=sum(r[1] for r in times)/(n or 1), tokens=sum(r[2] for r in times))
