"""
Маленький ML-классификатор на ОДНОМ признаке: days (сколько дней груз был в КЗ).

Модель (всего ДВА параметра w, b — это и есть вся "ИИ-шка"):
    z = w * days + b           ← линейная "оценка" (любое вещественное число)
    p = sigmoid(z)             ← превращаем в вероятность ∈ (0, 1)
    предсказание = 1 если p > 0.5 иначе 0

Сейчас мы НЕ обучаем модель — мы только показываем forward-pass:
вручную задаём (w, b) и смотрим, как меняется поведение.
"""
import csv
import math
from datetime import datetime


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def predict(days, w, b):
    z = w * days + b
    p = sigmoid(z)
    return p, (1 if p > 0.5 else 0)


def evaluate(rows, w, b):
    correct = fp = fn = 0
    for r in rows:
        # если груз не уехал в UZ — это не транзит по определению, ML не зовём
        if r["left_kz_date"] == "" or r["final_country"] != "UZ":
            predicted = 0
        else:
            days = (datetime.strptime(r["left_kz_date"], "%Y-%m-%d") -
                    datetime.strptime(r["arrived_kz_date"], "%Y-%m-%d")).days
            _, predicted = predict(days, w, b)
        actual = int(r["is_hidden_transit"])
        if predicted == actual:
            correct += 1
        elif predicted == 1:
            fp += 1
        else:
            fn += 1
    return correct, fp, fn


with open("shipments_v2.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

# --- 1. покажем форму sigmoid'а ---
print("Как выглядит sigmoid(z) = 1 / (1 + e^(-z)):")
print("  это S-образная кривая, переводящая R -> (0, 1).")
print()
for z in [-6, -4, -2, -1, 0, 1, 2, 4, 6]:
    bar = "#" * int(sigmoid(z) * 40)
    print(f"  sigmoid({z:>3}) = {sigmoid(z):.3f}  {bar}")
print()
print("Ключевое:  sigmoid(z) > 0.5  ⇔  z > 0.")
print("Значит:    p > 0.5  ⇔  w*days + b > 0  ⇔  days > -b/w  (если w<0).")
print("Т.е. модель — это ПОРОГ days = -b/w. ML просто находит его сама.")
print()

# --- 2. пробуем разные (w, b) руками ---
print("=" * 70)
print("Прогон с разными (w, b) на shipments_v2.csv (39 транзитов из 100):")
print()
print(f"{'w':>8} {'b':>8}  порог days   {'точность':>10}  {'FP':>4}  {'FN':>4}  комментарий")
print("-" * 90)

cases = [
    (-1.0, 7.0,  "повторяет хардкод: days <= 7"),
    (-1.0, 14.0, "сдвинули порог на 14"),
    (-0.5, 7.0,  "тот же порог 14, но более пологий sigmoid"),
    (-2.0, 28.0, "опять порог 14, но крутой sigmoid (увереннее у краёв)"),
    (1.0,  -10.0, "ПЛОХОЙ знак w: больше дней = транзит. Должно быть хуже"),
    (0.0,  0.0,  "вырожденный случай: p = 0.5 всегда — модель ничего не знает"),
]
for w, b, comment in cases:
    threshold = -b / w if w != 0 else float("nan")
    correct, fp, fn = evaluate(rows, w, b)
    print(f"{w:>8.2f} {b:>8.2f}  {threshold:>10.2f}   {correct:>3}/100   "
          f"{fp:>4}  {fn:>4}  {comment}")
