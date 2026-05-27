"""
Сметает порог `days <= threshold` от 1 до 25 на каждом датасете
и находит ЛУЧШИЙ возможный порог. Это потолок одно-признакового детектора:
ни хардкод, ни одно-признаковый ML не могут превзойти эту цифру —
её достижение и есть "оптимальное" решение на одном признаке.
"""
import csv
from datetime import datetime


def evaluate(rows, threshold):
    correct = fp = fn = 0
    for r in rows:
        if r["left_kz_date"] == "" or r["final_country"] != "UZ":
            predicted = 0
        else:
            d = (datetime.strptime(r["left_kz_date"], "%Y-%m-%d") -
                 datetime.strptime(r["arrived_kz_date"], "%Y-%m-%d")).days
            predicted = 1 if d <= threshold else 0
        actual = int(r["is_hidden_transit"])
        if predicted == actual:
            correct += 1
        elif predicted == 1:
            fp += 1
        else:
            fn += 1
    return correct, fp, fn


for filename in ["shipments.csv", "shipments_v2.csv", "shipments_v3.csv"]:
    try:
        with open(filename, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        continue

    n = len(rows)
    hidden = sum(int(r["is_hidden_transit"]) for r in rows)
    baseline = n - hidden  # точность тупой стратегии "всем 0"

    print(f"\n=== {filename}  ({n} строк, {hidden} транзитов) ===")
    print(f"Baseline 'всем 0':  {baseline}/{n} = {100*baseline/n:.1f}%")
    print(f"{'thr':>5} {'acc':>5} {'FP':>4} {'FN':>4}")

    best_thr, best_correct, best_fp, best_fn = -1, -1, 0, 0
    for thr in range(1, 26):
        c, fp, fn = evaluate(rows, thr)
        if thr in (3, 7, 10, 14, 17, 21):
            print(f"<= {thr:>2}  {c:>3}  {fp:>3}  {fn:>3}")
        if c > best_correct:
            best_thr, best_correct, best_fp, best_fn = thr, c, fp, fn

    print(f"  ЛУЧШИЙ: thr={best_thr},  acc={best_correct}/{n} = {100*best_correct/n:.1f}%,  "
          f"FP={best_fp}, FN={best_fn}")
    print(f"  Прирост над baseline: +{best_correct - baseline} ({100*(best_correct-baseline)/n:+.1f}%)")
