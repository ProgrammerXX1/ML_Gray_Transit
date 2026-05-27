"""
Стадия 1b: добавляем Идею 2 — ТИП ГРУЗА влияет на вероятность скрытого транзита.

К Идее 1 (размытая граница 7 дней) добавляем:
    электроника, бытовая техника, автозапчасти → P(транзит) = 60%   (sensitive)
    металлопрокат, удобрения, химия            → P(транзит) = 30%   (neutral)
    зерно, мука, лес                           → P(транзит) = 5%    (bulk)

Идея простая: реальные схемщики везут "полезные" товары (электроника, запчасти),
а не зерно. Хардкод на одном `days` это игнорирует — он не видит cargo вообще.
"""
import csv
import random
import sys
from datetime import datetime, timedelta
from collections import defaultdict

random.seed(42)

# Опционально из argv: N строк и имя выходного файла
N = 100
out_filename = "shipments_v3.csv"
if len(sys.argv) > 1:
    N = int(sys.argv[1])
if len(sys.argv) > 2:
    out_filename = sys.argv[2]

ru_cities = ["Челябинск", "Омск", "Курган", "Барнаул", "Оренбург", "Новосибирск", "Самара"]
kz_cities = ["Астана", "Алматы", "Караганда", "Шымкент", "Костанай", "Павлодар"]
uz_cities = ["Ташкент", "Самарканд", "Бухара", "Андижан"]

sensitive = ["электроника", "бытовая техника", "автозапчасти"]
neutral   = ["металлопрокат", "удобрения", "химия"]
bulk      = ["зерно", "мука", "лес"]
all_cargo = sensitive + neutral + bulk

prob_hidden = {**{c: 0.60 for c in sensitive},
               **{c: 0.30 for c in neutral},
               **{c: 0.05 for c in bulk}}

start_date = datetime(2026, 1, 1)

rows = []
for i in range(1, N + 1):
    sent_date = start_date + timedelta(days=random.randint(0, 90))
    transit_days = random.randint(1, 5)
    arrived_kz = sent_date + timedelta(days=transit_days)

    cargo = random.choice(all_cargo)
    is_hidden = random.random() < prob_hidden[cargo]

    if is_hidden:
        days_in_kz = random.randint(4, 14)
        date_left_kz = arrived_kz + timedelta(days=days_in_kz)
        final_dest = random.choice(uz_cities)
        final_country = "UZ"
    else:
        if random.random() < 0.5:
            date_left_kz = None
            final_dest = "—"
            final_country = "KZ"
        else:
            if random.random() < 0.3:
                days_in_kz = random.randint(5, 7)
            else:
                days_in_kz = random.randint(8, 60)
            date_left_kz = arrived_kz + timedelta(days=days_in_kz)
            final_dest = random.choice(uz_cities)
            final_country = "UZ"

    rows.append({
        "shipment_id": f"RU-{i:04d}",
        "origin": random.choice(ru_cities),
        "declared_destination": random.choice(kz_cities),
        "cargo_type": cargo,
        "weight_tons": round(random.uniform(5, 60), 1),
        "sent_date": sent_date.strftime("%Y-%m-%d"),
        "arrived_kz_date": arrived_kz.strftime("%Y-%m-%d"),
        "left_kz_date": date_left_kz.strftime("%Y-%m-%d") if date_left_kz else "",
        "final_destination": final_dest,
        "final_country": final_country,
        "is_hidden_transit": 1 if is_hidden else 0,
    })

with open(out_filename, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

hidden = sum(r["is_hidden_transit"] for r in rows)
print(f"Сгенерировано {len(rows)} строк, скрытых транзитов: {hidden}")

# разрез по типу груза
print("\nРазбивка по типу груза:")
stats = defaultdict(lambda: [0, 0])
for r in rows:
    stats[r["cargo_type"]][int(r["is_hidden_transit"])] += 1

print(f"  {'cargo':<18} {'всего':>6} {'транзит':>9} {'доля':>7}")
items = [(c, n0, n1, n0+n1, n1/(n0+n1)) for c, (n0, n1) in stats.items() if n0+n1 > 0]
for c, n0, n1, tot, frac in sorted(items, key=lambda x: -x[4]):
    print(f"  {c:<18} {tot:>6} {n1:>9} {100*frac:>6.0f}%")
