"""
Где живёт "уверенность" модели и почему её не видно в обычных ответах.

В ml_forward.py мы делали:
    p = sigmoid(z)                       ← здесь рождается вероятность ∈ (0, 1)
    predicted = 1 if p > 0.5 else 0      ← здесь мы её ВЫБРАСЫВАЕМ

Сейчас НЕ выбрасываем — печатаем p как есть.
Берём руками подобранные веса (w=-1, b=14) — те, что дали 82% на v2.
"""
import csv
import math
from datetime import datetime


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


w, b = -1.0, 14.0   # ручной "лучший" набор

with open("shipments_v2.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# собираем только отгрузки, ушедшие в UZ — на них модель вообще говорит что-то
items = []
for r in rows:
    if r["left_kz_date"] == "" or r["final_country"] != "UZ":
        continue
    days = (datetime.strptime(r["left_kz_date"], "%Y-%m-%d") -
            datetime.strptime(r["arrived_kz_date"], "%Y-%m-%d")).days
    z = w * days + b
    p = sigmoid(z)
    items.append({
        "id": r["shipment_id"], "days": days, "z": z, "p": p,
        "predicted": 1 if p > 0.5 else 0,
        "actual": int(r["is_hidden_transit"]),
    })

# сортируем по p (по убыванию) — самые "уверенно транзит" вверху
items.sort(key=lambda x: -x["p"])

print(f"Модель: p = sigmoid({w}·days + {b})")
print(f"Показаны только отгрузки, ушедшие в UZ ({len(items)} штук из 100)")
print()
print(f"{'id':>9}  days   z       p      pred  actual  что модель имеет в виду")
print("-" * 95)
for it in items:
    p = it["p"]
    if   p > 0.95: comment = "почти точно транзит"
    elif p > 0.70: comment = "скорее транзит"
    elif p > 0.55: comment = "вроде транзит, но неуверенна"
    elif p > 0.45: comment = "почти не знает"
    elif p > 0.30: comment = "вроде не транзит, но неуверенна"
    elif p > 0.05: comment = "скорее не транзит"
    else:          comment = "почти точно не транзит"
    mark = " " if it["predicted"] == it["actual"] else "X"
    print(f"{it['id']:>9}  {it['days']:>4}  {it['z']:>+5.1f}  {p:.3f}    "
          f"{it['predicted']:>2}     {it['actual']:>2}    {mark} {comment}")

# ---------------------------------------------------------------
print()
print("=" * 80)
print("ЗАЧЕМ это нужно: ПОРОГ — бизнес-решение, не математика.")
print("Меняя порог (cutoff), мы выбираем: ловить больше (рискуем FP)")
print("или ловить меньше (рискуем FN). Это диалог с заказчиком, а не с CPU.")
print()
print(f"{'cutoff p':>10}   flagged   правильно   FP    FN")
print("-" * 55)
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    flagged = correct = fp = fn = 0
    for r in rows:
        if r["left_kz_date"] == "" or r["final_country"] != "UZ":
            predicted = 0
        else:
            d = (datetime.strptime(r["left_kz_date"], "%Y-%m-%d") -
                 datetime.strptime(r["arrived_kz_date"], "%Y-%m-%d")).days
            predicted = 1 if sigmoid(w * d + b) > thr else 0
        actual = int(r["is_hidden_transit"])
        if predicted == 1:
            flagged += 1
        if predicted == actual:
            correct += 1
        elif predicted == 1:
            fp += 1
        else:
            fn += 1
    print(f"{thr:>10.2f}   {flagged:>5}      {correct:>3}/100    {fp:>3}   {fn:>3}")
