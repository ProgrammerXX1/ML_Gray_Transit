"""
Стадия 1a: добавляем ТОЛЬКО Идею 1 — размытую границу 7 дней.

Изменения по сравнению с v1:
  скрытый транзит:           дни в КЗ ∈ [4, 14]   (было [1, 7])
                             т.е. схемы научились ждать дольше.
  легитимный отъезд в UZ:    в 30% случаев укладывается в [5, 7] дней
                             (раньше всегда [8, 60]) — это честный перевалочный
                             бизнес, и он попадает в "подозрительную зону".

Метка is_hidden_transit остаётся честной — мы знаем правду, потому что
сами генерируем данные. ML-модели позже мы будем подавать только x, без правды.
"""
import csv
import random
from datetime import datetime, timedelta

random.seed(42)

ru_cities = ["Челябинск", "Омск", "Курган", "Барнаул", "Оренбург", "Новосибирск", "Самара"]
kz_cities = ["Астана", "Алматы", "Караганда", "Шымкент", "Костанай", "Павлодар"]
uz_cities = ["Ташкент", "Самарканд", "Бухара", "Андижан"]
cargo_types = ["зерно", "мука", "металлопрокат", "лес", "удобрения",
               "электроника", "бытовая техника", "автозапчасти", "химия"]

start_date = datetime(2026, 1, 1)

rows = []
for i in range(1, 101):
    sent_date = start_date + timedelta(days=random.randint(0, 90))
    transit_days = random.randint(1, 5)
    arrived_kz = sent_date + timedelta(days=transit_days)

    is_hidden = random.random() < 0.3

    if is_hidden:
        # NEW: схема адаптировалась, разброс шире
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
            # NEW: 30% легитимных едут быстро (за [5,7] дней) — это шум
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
        "cargo_type": random.choice(cargo_types),
        "weight_tons": round(random.uniform(5, 60), 1),
        "sent_date": sent_date.strftime("%Y-%m-%d"),
        "arrived_kz_date": arrived_kz.strftime("%Y-%m-%d"),
        "left_kz_date": date_left_kz.strftime("%Y-%m-%d") if date_left_kz else "",
        "final_destination": final_dest,
        "final_country": final_country,
        "is_hidden_transit": 1 if is_hidden else 0,
    })

with open("shipments_v2.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

hidden = sum(r["is_hidden_transit"] for r in rows)
print(f"Сгенерировано {len(rows)} строк, скрытых транзитов: {hidden}")
