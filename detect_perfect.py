"""
ХАРДКОД ОРАКУЛА: мы подсматриваем в generate_dataset_v3.py и берём
ТОЧНУЮ ту же таблицу вероятностей, по которой данные генерировались.
Это лучшее, что в принципе можно записать рукой — мы знаем правду.

Вопрос: даст ли это 100%? Спойлер: нет, не даст. Покажу почему.
"""
import csv
from datetime import datetime

# СКОПИРОВАНО ИЗ generate_dataset_v3.py — это правда о наших данных
PROB_HIDDEN = {
    "электроника": 0.60, "бытовая техника": 0.60, "автозапчасти": 0.60,
    "металлопрокат": 0.30, "удобрения": 0.30, "химия": 0.30,
    "зерно": 0.05, "мука": 0.05, "лес": 0.05,
}

# Идеальная Bayes-оптимальная стратегия: предсказать тот класс,
# который чаще встречается при данных признаках
def oracle_predict(row):
    if row["left_kz_date"] == "" or row["final_country"] != "UZ":
        return 0
    days = (datetime.strptime(row["left_kz_date"], "%Y-%m-%d") -
            datetime.strptime(row["arrived_kz_date"], "%Y-%m-%d")).days
    # транзит по нашему генератору живёт в [4, 14]. вне — точно не транзит
    if days < 4 or days > 14:
        return 0
    # внутри [4, 14] — флажим, если категория "рисковая" (P > 0.5)
    return 1 if PROB_HIDDEN[row["cargo_type"]] > 0.5 else 0


with open("shipments_v3_big.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

correct = fp = fn = 0
for r in rows:
    predicted = oracle_predict(r)
    actual = int(r["is_hidden_transit"])
    if predicted == actual:
        correct += 1
    elif predicted == 1:
        fp += 1
    else:
        fn += 1

n = len(rows)
hidden = sum(int(r["is_hidden_transit"]) for r in rows)
print(f"ИДЕАЛЬНЫЙ ХАРДКОД (с подсмотренной таблицей P(hidden|cargo)):")
print(f"  {correct}/{n} = {100*correct/n:.1f}%   FP={fp}  FN={fn}")
print()
print(f"Для сравнения:")
print(f"  ML на (days, cargo):                  88.6%")
print(f"  Хардкод days<=7 (что ты начал с):     66.4%")
print(f"  Baseline 'всем 0':                    66.2%")
print(f"  Идеальный хардкод (этот скрипт):      {100*correct/n:.1f}%")
print()
print(f"Bayes-предел на этих признаках: ~{100*correct/n:.0f}%.")
print(f"100% невозможно, даже зная истинное правило, по которому генерили данные.")
print(f"Причина: в данных есть ВНУТРЕННИЙ ШУМ — 60% электроники транзит,")
print(f"но КАКАЯ КОНКРЕТНО из 10 партий — случайно, и (days, cargo) этого не различают.")
