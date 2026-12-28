import json
import statistics
import time
from pathlib import Path

import mlflow
from model import Annotator, MODEL, PROMPTS


def run() -> None:
    """Compare review policies on identical model outputs and export MLflow runs."""
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("support")
    model = Annotator()
    rows = []
    for line in Path("eval/cases.txt").read_text(encoding="utf8").splitlines():
        gold, text = line.split("|")
        start = time.perf_counter()
        pred = model.predict(text)
        rows.append(dict(text=text, gold=gold, ms=(time.perf_counter()-start)*1000, **pred))
    results = []
    for threshold in [.005, .02]:
        auto = [r for r in rows if r["label"] == r["check_label"] and r["gap"] >= threshold]
        metrics = dict(accuracy=statistics.mean(r["label"] == r["gold"] for r in rows),
                       review_rate=1-len(auto)/len(rows), accepted=len(auto),
                       mean_ms=statistics.mean(r["ms"] for r in rows),
                       auto_accuracy=statistics.mean(r["label"] == r["gold"] for r in auto))
        with mlflow.start_run() as active:
            mlflow.log_params(dict(model=MODEL, threshold=threshold, n=len(rows), prompts=str(PROMPTS)))
            mlflow.log_metrics(metrics)
            mlflow.log_dict({"rows": rows}, "predictions.json")
        data = mlflow.get_run(active.info.run_id).data
        results.append(dict(id=active.info.run_id, params=data.params, metrics=data.metrics))
        print(metrics)
    Path("eval/results.json").write_text(json.dumps(dict(runs=results, rows=rows),
        ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
