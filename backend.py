"""
FastAPI бэкенд для визуализации нашей ML-модели.

Запуск:
    python -m uvicorn backend:app --reload --port 8000
Открыть в браузере:
    http://localhost:8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import csv
import json
import math
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent

app = FastAPI(title="Transit Detector — учебная модель")

# --- грузим обученную модель из weights.json ---
with open(BASE / "weights.json", encoding="utf-8") as f:
    MODEL = json.load(f)
W = MODEL["w"]
B = MODEL["b"]
CARGO_TYPES = MODEL["cargo_types"]
DAYS_NORM = MODEL["days_normalize"]

# --- грузим датасет один раз в память ---
DATASET_FILE = "shipments_v3_big.csv"
with open(BASE / DATASET_FILE, encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def days_of(row):
    if not row["left_kz_date"]:
        return None
    return (datetime.strptime(row["left_kz_date"], "%Y-%m-%d") -
            datetime.strptime(row["arrived_kz_date"], "%Y-%m-%d")).days


def predict_p(days: float, cargo: str):
    if cargo not in CARGO_TYPES:
        return None
    z = B + W[0] * (days / DAYS_NORM)
    for i, c in enumerate(CARGO_TYPES):
        if c == cargo:
            z += W[1 + i]
            break
    return sigmoid(z)


@app.get("/api/model")
def api_model():
    return {
        "w_days": W[0],
        "w_cargo": dict(zip(CARGO_TYPES, W[1:])),
        "b": B,
        "days_normalize": DAYS_NORM,
        "trained_on": MODEL["trained_on"],
        "final_accuracy": MODEL["final_accuracy"],
        "n_params": len(W) + 1,
    }


class PredictReq(BaseModel):
    days: float
    cargo: str


@app.post("/api/predict")
def api_predict(req: PredictReq):
    p = predict_p(req.days, req.cargo)
    if p is None:
        raise HTTPException(400, f"unknown cargo: {req.cargo}")
    return {
        "days": req.days,
        "cargo": req.cargo,
        "p": p,
        "prediction": 1 if p > 0.5 else 0,
    }


@app.get("/api/curves")
def api_curves():
    out = {}
    for c in CARGO_TYPES:
        out[c] = [{"x": d, "y": predict_p(d, c)} for d in range(0, 31)]
    return out


@app.get("/api/scatter")
def api_scatter():
    out = []
    for r in ROWS:
        d = days_of(r)
        if d is None or r["final_country"] != "UZ":
            continue
        out.append({
            "id": r["shipment_id"],
            "days": d,
            "p": predict_p(d, r["cargo_type"]),
            "actual": int(r["is_hidden_transit"]),
            "cargo": r["cargo_type"],
        })
    return out


# --- стратегии для сравнения ---
PROB_HIDDEN = {
    "электроника": 0.60, "бытовая техника": 0.60, "автозапчасти": 0.60,
    "металлопрокат": 0.30, "удобрения": 0.30, "химия": 0.30,
    "зерно": 0.05, "мука": 0.05, "лес": 0.05,
}


def evaluate(strategy):
    correct = fp = fn = 0
    for r in ROWS:
        actual = int(r["is_hidden_transit"])
        pred = strategy(r)
        if pred == actual:
            correct += 1
        elif pred == 1:
            fp += 1
        else:
            fn += 1
    return correct, fp, fn


def s_baseline(r):
    return 0


def s_hardcode7(r):
    d = days_of(r)
    if d is None or r["final_country"] != "UZ":
        return 0
    return 1 if d <= 7 else 0


def s_hardcode14(r):
    d = days_of(r)
    if d is None or r["final_country"] != "UZ":
        return 0
    return 1 if d <= 14 else 0


def s_oracle(r):
    d = days_of(r)
    if d is None or r["final_country"] != "UZ":
        return 0
    if d < 4 or d > 14:
        return 0
    return 1 if PROB_HIDDEN[r["cargo_type"]] > 0.5 else 0


def s_ml(r):
    d = days_of(r)
    if d is None or r["final_country"] != "UZ":
        return 0
    return 1 if predict_p(d, r["cargo_type"]) > 0.5 else 0


@app.get("/api/compare")
def api_compare():
    strategies = [
        ("Baseline (всем 0)", s_baseline,
         "тупо предсказать всем что не транзит"),
        ("Хардкод days ≤ 7", s_hardcode7,
         "правило, с которого ты начал — оно сейчас бесполезно"),
        ("Лучший одно-признак (days ≤ 14)", s_hardcode14,
         "лучший возможный порог на одной фиче"),
        ("Идеальный хардкод-оракул", s_oracle,
         "хардкод с подсмотренной таблицей P(hidden|cargo) — упрётся в Bayes-потолок"),
        ("ML на (days, cargo)", s_ml,
         "наша обученная логистическая регрессия — 11 чисел"),
    ]
    n = len(ROWS)
    out = []
    for name, fn_strategy, note in strategies:
        c, fp, fn = evaluate(fn_strategy)
        out.append({"name": name, "correct": c, "fp": fp, "fn": fn,
                    "accuracy": c / n, "note": note})
    return {
        "n": n,
        "hidden": sum(int(r["is_hidden_transit"]) for r in ROWS),
        "strategies": out,
    }


@app.get("/api/threshold-sweep")
def api_threshold_sweep():
    """Прогон по cutoff'ам ML-модели от 0 до 1, чтобы видеть trade-off FP/FN."""
    out = []
    for thr_i in range(1, 100):
        thr = thr_i / 100
        correct = fp = fn = 0
        for r in ROWS:
            actual = int(r["is_hidden_transit"])
            d = days_of(r)
            if d is None or r["final_country"] != "UZ":
                pred = 0
            else:
                p = predict_p(d, r["cargo_type"])
                pred = 1 if p > thr else 0
            if pred == actual:
                correct += 1
            elif pred == 1:
                fp += 1
            else:
                fn += 1
        out.append({"threshold": thr, "correct": correct, "fp": fp, "fn": fn})
    return out


@app.get("/")
def root():
    return FileResponse(BASE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
