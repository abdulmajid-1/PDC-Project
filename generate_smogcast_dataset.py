"""SmogCast synthetic dataset generator (instructor's logic, with grid size / seed / output dir as arguments).
Usage: python generate_smogcast_dataset.py [ROWS COLS] [OUTPUT_DIR]
Defaults: 64 64 SmogCast_Dataset   (seed fixed at 42, 48 hours)"""
import csv, json, math, random, os, sys

ROWS = int(sys.argv[1]) if len(sys.argv) > 2 else 64
COLS = int(sys.argv[2]) if len(sys.argv) > 2 else 64
OUTPUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "SmogCast_Dataset"
HOURS, SEED = 48, 42
random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def gaussian(x, y, cx, cy, spread):
    return math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * spread ** 2))

hotspots = [(15, 18, 90, 7), (45, 20, 75, 9), (30, 48, 110, 8), (52, 50, 65, 6)]
with open(os.path.join(OUTPUT_DIR, "initial_conditions.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["row", "col", "pm25_ug_m3"])
    for i in range(ROWS):
        for j in range(COLS):
            pm = 35.0 + 8 * math.sin(i / 10) + 6 * math.cos(j / 12)
            for hx, hy, inten, spr in hotspots:
                pm += inten * gaussian(i, j, hx, hy, spr)
            pm += random.uniform(-2, 2)
            w.writerow([i, j, round(max(5.0, pm), 3)])

with open(os.path.join(OUTPUT_DIR, "hourly_forcing.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["hour","row","col","emission_ug_m3_h","wind_u_m_s","wind_v_m_s","temperature_c","relative_humidity_pct"])
    for hour in range(HOURS):
        temp = 27 + 7 * math.sin(2 * math.pi * (hour - 8) / 24)
        hum = 60 - 15 * math.sin(2 * math.pi * (hour - 8) / 24)
        traffic = 0.5 + 0.8 * math.exp(-((hour - 8) ** 2) / 12) + 0.9 * math.exp(-((hour - 18) ** 2) / 15)
        for i in range(ROWS):
            for j in range(COLS):
                e = 2.0 + 8 * gaussian(i, j, 15, 18, 8) + 7 * gaussian(i, j, 45, 20, 10) + 9 * gaussian(i, j, 30, 48, 9)
                e = e * traffic + random.uniform(0, 0.5)
                u = 2.5 + 0.5 * math.sin(hour / 6) + random.uniform(-0.2, 0.2)
                v = 1.0 + 0.4 * math.cos(hour / 8) + random.uniform(-0.2, 0.2)
                u += 0.2 * math.sin(i / 10); v += 0.2 * math.cos(j / 10)
                w.writerow([hour, i, j, round(e, 3), round(u, 3), round(v, 3), round(temp, 2), round(hum, 2)])

meta = {"project": "SmogCast", "dataset_type": "Synthetic", "rows": ROWS, "columns": COLS,
        "simulation_hours": HOURS, "time_step_hours": 1, "random_seed": SEED}
with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=4)
print(f"Generated {ROWS}x{COLS} dataset, {HOURS} h, in {OUTPUT_DIR}/")
