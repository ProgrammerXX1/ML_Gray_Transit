"""
Полный ML-цикл: 10 признаков (days + 9 one-hot для cargo), 11 параметров,
обучение градиентным спуском с нуля, без библиотек.

Цель: побить потолок 85% одного признака.
"""
import csv
import math
import sys
import json
from datetime import datetime

filename = sys.argv[1] if len(sys.argv) > 1 else "shipments_v3.csv"

# фиксированный порядок категорий — словарь one-hot
CARGO_TYPES = ["электроника", "бытовая техника", "автозапчасти",
               "металлопрокат", "удобрения", "химия",
               "зерно", "мука", "лес"]
N_CARGO = len(CARGO_TYPES)


def onehot(c):
    v = [0.0] * N_CARGO
    v[CARGO_TYPES.index(c)] = 1.0
    return v


def days_of(row):
    return (datetime.strptime(row["left_kz_date"], "%Y-%m-%d") -
            datetime.strptime(row["arrived_kz_date"], "%Y-%m-%d")).days


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def predict_p(x, w, b):
    z = b + sum(wi * xi for wi, xi in zip(w, x))
    return sigmoid(z)


def loss(X, Y, w, b):
    total = 0.0
    for x, y in zip(X, Y):
        p = predict_p(x, w, b)
        p = min(max(p, 1e-12), 1 - 1e-12)
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(X)


def full_accuracy(rows, w, b):
    correct = 0
    for r in rows:
        if r["left_kz_date"] == "" or r["final_country"] != "UZ":
            predicted = 0
        else:
            x = [days_of(r) / 30.0] + onehot(r["cargo_type"])
            predicted = 1 if predict_p(x, w, b) > 0.5 else 0
        if predicted == int(r["is_hidden_transit"]):
            correct += 1
    return correct


# --- загрузка и фичеризация ---
print(f"Источник данных: {filename}")
with open(filename, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

X, Y = [], []
for r in rows:
    if r["left_kz_date"] == "" or r["final_country"] != "UZ":
        continue
    X.append([days_of(r) / 30.0] + onehot(r["cargo_type"]))
    Y.append(int(r["is_hidden_transit"]))

N_FEAT = len(X[0])
print(f"Подаём в модель {len(X)} отгрузок (только ушедшие в UZ).")
print(f"Размерность входа: {N_FEAT} (1 для days + {N_CARGO} one-hot для cargo)")
print()

# --- инициализация и обучение ---
w = [0.0] * N_FEAT
b = 0.0
lr = 0.5
epochs = 3000

print(f"Старт (w=0, b=0):  acc = {full_accuracy(rows, w, b)}/100")
print(f"Learning rate η = {lr},  epochs = {epochs}")
print()
print(f"{'epoch':>6} {'loss':>10} {'accuracy':>11}")
print("-" * 35)

milestones = {0, 50, 100, 200, 500, 1000, 1500, 2000, 3000}
for epoch in range(epochs + 1):
    grad_w = [0.0] * N_FEAT
    grad_b = 0.0
    for x, y in zip(X, Y):
        p = predict_p(x, w, b)
        err = p - y                              # <-- сердце метода
        for i in range(N_FEAT):
            grad_w[i] += err * x[i]
        grad_b += err
    n = len(X)
    for i in range(N_FEAT):
        w[i] -= lr * grad_w[i] / n
    b -= lr * grad_b / n

    if epoch in milestones:
        L = loss(X, Y, w, b)
        acc = full_accuracy(rows, w, b)
        print(f"{epoch:>6} {L:>10.4f}    {acc:>4}/{len(rows)}  = {100*acc/len(rows):.1f}%")

# --- веса и интерпретация ---
print()
print("=" * 60)
print("ВЫУЧЕННЫЕ ВЕСА:")
print(f"  w_days/30 = {w[0]:+.3f}   (умножается на days/30; "
      f"эффект на 1 день = {w[0]/30:+.4f})")
print(f"  b         = {b:+.3f}   (смещение)")
print()
print("  Веса cargo (положительные → больше склонность к транзиту):")
pairs = sorted(zip(CARGO_TYPES, w[1:]), key=lambda x: -x[1])
for c, wi in pairs:
    print(f"    {c:<18} {wi:+.3f}")

# --- сравнение с хардкод-альтернативами ---
def threshold_acc(rows, thr):
    correct = 0
    for r in rows:
        if r["left_kz_date"] == "" or r["final_country"] != "UZ":
            predicted = 0
        else:
            d = days_of(r)
            predicted = 1 if d <= thr else 0
        if predicted == int(r["is_hidden_transit"]):
            correct += 1
    return correct

n_total = len(rows)
n_hidden = sum(int(r["is_hidden_transit"]) for r in rows)
baseline = n_total - n_hidden

best_thr = max(range(1, 30), key=lambda t: threshold_acc(rows, t))
best_thr_acc = threshold_acc(rows, best_thr)
final_acc = full_accuracy(rows, w, b)

print()
print("=" * 60)
print(f"СРАВНЕНИЕ на {filename} ({n_total} отгрузок, {n_hidden} транзитов):")
print(f"  Baseline 'всем 0':                  {baseline}/{n_total} = {100*baseline/n_total:.1f}%")
print(f"  Хардкод days<=7:                    "
      f"{threshold_acc(rows, 7)}/{n_total} = {100*threshold_acc(rows, 7)/n_total:.1f}%")
print(f"  Лучший одно-признак (days<={best_thr}):   "
      f"{best_thr_acc}/{n_total} = {100*best_thr_acc/n_total:.1f}%")
print(f"  ML на (days, cargo):                "
      f"{final_acc}/{n_total} = {100*final_acc/n_total:.1f}%")
print(f"  Прирост ML над baseline:            +{final_acc - baseline} пунктов "
      f"({100*(final_acc-baseline)/n_total:+.1f}%)")
print(f"  Прирост ML над лучшим одно-признак: "
      f"{100*(final_acc-best_thr_acc)/n_total:+.1f}%")

# --- сохраняем модель (это и есть "обученная модель" — 11 чисел) ---
model = {
    "w": w,
    "b": b,
    "cargo_types": CARGO_TYPES,
    "days_normalize": 30.0,
    "trained_on": filename,
    "final_accuracy": final_acc / n_total,
}
with open("weights.json", "w", encoding="utf-8") as f:
    json.dump(model, f, ensure_ascii=False, indent=2)
print(f"\nМодель сохранена в weights.json ({len(w) + 1} чисел).")
