"""
Детектор скрытого транзита БЕЗ ML.
Просто if-условие: ушёл в UZ за ≤7 дней → скрытый транзит.

Использование:
    python detect_simple.py shipments.csv      # без аргумента берёт shipments.csv
    python detect_simple.py shipments_v2.csv
    python detect_simple.py shipments_v2.csv -v   # показать примеры ошибок
"""
import sys
import csv
from datetime import datetime

filename = "shipments.csv"
verbose = False
for arg in sys.argv[1:]:
    if arg == "-v":
        verbose = True
    else:
        filename = arg

with open(filename, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

correct = 0
fp = 0   # false positive: сказали "транзит", а оно норм
fn = 0   # false negative: пропустили реальный транзит
fp_examples = []
fn_examples = []

for r in rows:
    if r["left_kz_date"] == "" or r["final_country"] != "UZ":
        predicted = 0
        days = None
    else:
        days = (datetime.strptime(r["left_kz_date"], "%Y-%m-%d") -
                datetime.strptime(r["arrived_kz_date"], "%Y-%m-%d")).days
        predicted = 1 if days <= 7 else 0

    actual = int(r["is_hidden_transit"])
    if predicted == actual:
        correct += 1
    elif predicted == 1 and actual == 0:
        fp += 1
        if len(fp_examples) < 3:
            fp_examples.append((r["shipment_id"], r["cargo_type"], days))
    else:
        fn += 1
        if len(fn_examples) < 3:
            fn_examples.append((r["shipment_id"], r["cargo_type"], days))

n = len(rows)
print(f"Файл: {filename}")
print(f"Точность:        {correct}/{n} = {100*correct/n:.1f}%")
print(f"False positives: {fp}  (сказали транзит, оказалось норм)")
print(f"False negatives: {fn}  (пропустили реальный транзит)")
if verbose:
    print("Примеры FP (id, груз, дней в КЗ):", fp_examples)
    print("Примеры FN (id, груз, дней в КЗ):", fn_examples)
