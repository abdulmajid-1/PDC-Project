import csv, json, math, random, os, sys, argparse

def generate(rows, cols, hours, seed, output_dir):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    def gaussian(x, y, cx, cy, spread):
        d = (x - cx) ** 2 + (y - cy) ** 2
        return math.exp(-d / (2 * spread ** 2))

    hotspots = [
        (rows * 0.23, cols * 0.28, 90, max(2, rows * 0.1)),
        (rows * 0.70, cols * 0.31, 75, max(2, rows * 0.12)),
        (rows * 0.47, cols * 0.75, 110, max(2, rows * 0.11)),
        (rows * 0.81, cols * 0.78, 65, max(2, rows * 0.08)),
    ]

    with open(os.path.join(output_dir, "initial_conditions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "col", "pm25_ug_m3"])
        for i in range(rows):
            for j in range(cols):
                pm25 = 35.0 + 8 * math.sin(i / 10) + 6 * math.cos(j / 12)
                for hx, hy, intensity, spread in hotspots:
                    pm25 += intensity * gaussian(i, j, hx, hy, spread)
                pm25 += random.uniform(-2, 2)
                pm25 = max(5.0, pm25)
                w.writerow([i, j, round(pm25, 3)])

    with open(os.path.join(output_dir, "hourly_forcing.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hour", "row", "col", "emission_ug_m3_h", "wind_u_m_s", "wind_v_m_s",
                     "temperature_c", "relative_humidity_pct"])
        for hour in range(hours):
            temperature = 27 + 7 * math.sin(2 * math.pi * (hour - 8) / 24)
            humidity = 60 - 15 * math.sin(2 * math.pi * (hour - 8) / 24)
            traffic = (0.5 + 0.8 * math.exp(-((hour - 8) ** 2) / 12)
                       + 0.9 * math.exp(-((hour - 18) ** 2) / 15))
            for i in range(rows):
                for j in range(cols):
                    emission = 2.0
                    for hx, hy, intensity, spread in hotspots:
                        emission += (intensity / 10.0) * gaussian(i, j, hx, hy, spread)
                    emission *= traffic
                    emission += random.uniform(0, 0.5)
                    wind_u = 2.5 + 0.5 * math.sin(hour / 6) + random.uniform(-0.2, 0.2)
                    wind_v = 1.0 + 0.4 * math.cos(hour / 8) + random.uniform(-0.2, 0.2)
                    w.writerow([hour, i, j, round(emission, 3), round(wind_u, 3),
                                round(wind_v, 3), round(temperature, 2), round(humidity, 2)])

    meta = {
        "project": "SmogCast", "dataset_type": "Synthetic",
        "rows": rows, "columns": cols, "simulation_hours": hours,
        "time_step_hours": 1, "random_seed": seed
    }
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=4)

    print(f"Generated {rows}x{cols} x {hours}h -> {output_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--cols", type=int, default=64)
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, default="SmogCast_Dataset")
    args = p.parse_args()
    generate(args.rows, args.cols, args.hours, args.seed, args.output)
