"""
Использование обученной модели на новых отгрузках.

Здесь НЕТ обучения. Это чистый инференс: загрузил веса, посчитал
sigmoid(w·x + b), выдал ответ. Так работает любой ML-сервис в проде.
"""
import json
import math
import sys


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


# --- грузим обученную модель ---
with open("weights.json", "r", encoding="utf-8") as f:
    model = json.load(f)

w = model["w"]
b = model["b"]
CARGO_TYPES = model["cargo_types"]
DAYS_NORM = model["days_normalize"]

print(f"Загружена модель: {len(w)} весов + 1 смещение = {len(w)+1} чисел.")
print(f"Обучена на {model['trained_on']}, тренировочная точность {model['final_accuracy']:.1%}.")
print(f"Это и ВСЯ модель. Никаких баз данных, эмбеддингов, BERT. Просто числа.")
print()


def predict(days, cargo):
    """Forward-pass: единственная операция в проде."""
    if cargo not in CARGO_TYPES:
        return None, f"⚠ неизвестная категория cargo: {cargo}"
    x = [days / DAYS_NORM] + [1.0 if c == cargo else 0.0 for c in CARGO_TYPES]
    z = b + sum(wi * xi for wi, xi in zip(w, x))
    p = sigmoid(z)
    return p, "СКРЫТЫЙ ТРАНЗИТ" if p > 0.5 else "норм"


def confidence(p):
    if   p > 0.95: return "почти точно транзит"
    elif p > 0.70: return "скорее транзит"
    elif p > 0.55: return "вроде транзит, но неуверенна"
    elif p > 0.45: return "не знает"
    elif p > 0.30: return "вроде не транзит"
    elif p > 0.05: return "скорее не транзит"
    else:          return "почти точно не транзит"


# --- если запустили с аргументами, режим "одна отгрузка" ---
if len(sys.argv) == 3:
    days = int(sys.argv[1])
    cargo = sys.argv[2]
    p, decision = predict(days, cargo)
    if p is None:
        print(decision); sys.exit(1)
    print(f"Отгрузка: days={days}, cargo={cargo!r}")
    print(f"  p = {p:.3f}  →  {decision}  ({confidence(p)})")
    sys.exit(0)

# --- иначе показываем тестовый сценарий из нескольких отгрузок ---
test_cases = [
    (5,  "электроника",     "быстро + рисковый груз"),
    (5,  "мука",             "быстро + безопасный груз"),
    (30, "электроника",      "долго + рисковый — длительность спасает?"),
    (3,  "автозапчасти",     "очень быстро + рисковый"),
    (12, "химия",            "средне + средне-рисковый"),
    (10, "зерно",            "быстро-средне + безопасный"),
    (7,  "бытовая техника",  "на границе + рисковый"),
    (14, "удобрения",        "пограничный + средне-рисковый"),
    (40, "автозапчасти",     "долго + рисковый — должно быть НЕ транзит"),
]

print(f"{'days':>5} {'cargo':<18} {'p':>7}  {'решение':<22}  комментарий")
print("-" * 95)
for days, cargo, comment in test_cases:
    p, decision = predict(days, cargo)
    print(f"{days:>5} {cargo:<18} {p:.3f}  {decision:<22}  {comment}")

print()
print("Хочешь проверить свою отгрузку?")
print('  python ml_predict.py <days> "<cargo>"')
print('  пример:  python ml_predict.py 9 "автозапчасти"')
