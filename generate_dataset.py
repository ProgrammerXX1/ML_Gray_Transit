"""
Генератор синтетического датасета жд-перевозок РФ -> КЗ.
Правило (по твоей формулировке):
  скрытый транзит = груз ушёл из КЗ в UZ в течение 7 дней после прибытия.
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

    is_hidden = random.random() < 0.3   # ~30% — скрытый транзит

    if is_hidden:
        days_in_kz = random.randint(1, 7)              # уходит в течение 7 дней
        date_left_kz = arrived_kz + timedelta(days=days_in_kz)
        final_dest = random.choice(uz_cities)
        final_country = "UZ"
    else:
        if random.random() < 0.5:
            # остался в КЗ
            date_left_kz = None
            final_dest = "—"
            final_country = "KZ"
        else:
            # уехал в UZ, НО позже 7 дней — это легальный последующий экспорт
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

with open("shipments.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

hidden = sum(r["is_hidden_transit"] for r in rows)
print(f"Сгенерировано {len(rows)} строк, скрытых транзитов: {hidden}")
