#!/usr/bin/env python3
"""H7: чувствительность выбора порога min_days (недельный снимок 9–15.12).

Для min_days = 1..7 строим снимок (та же чистка: без country-house, дубль
110-school объединён), считаем LOO-CV по плотной сетке s, λ и сохраняем
результат. Проверяем, не держится ли вывод на произвольном пороге 4 дня.

Запуск: .venv/bin/python src/sensitivity_min_days.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_field as rf  # noqa: E402
from rbf import kernel, loo_tikhonov, project_km  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
START, END = "2026-12-09", "2026-12-15"

S_GRID = np.array(
    [
        1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 5.75, 6.0,
        6.25, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0,
        40.0, 50.0, 75.0, 100.0,
    ]
)
LAMS = np.concatenate([[0.0], np.logspace(-8, 2, 41)])


def main() -> None:
    RES.mkdir(exist_ok=True)
    stations = rf.load_stations()
    daily = rf.load_measurements("daily")
    rows_out = []
    print("H7: порог min_days (окно 9–15.12.2026):")
    for min_days in range(1, 8):
        vals = {}
        for slug, d in daily.items():
            xs = [v for ts, v in d.items() if START <= ts[:10] <= END]
            if len(xs) >= min_days:
                vals[slug] = float(np.mean(xs))
        rows, _, _ = rf.clean_snapshot(vals, stations)
        lat = np.array([r["lat"] for r in rows])
        lon = np.array([r["lon"] for r in rows])
        y = np.array([r["pm25"] for r in rows])
        x, yk, _ = project_km(lat, lon)
        xy = np.column_stack([x, yk])
        best = (float("inf"), None, None)
        for s in S_GRID:
            rmse = loo_tikhonov(kernel(xy, xy, float(s)), y, LAMS)
            i = int(np.argmin(rmse))
            if rmse[i] < best[0]:
                best = (float(rmse[i]), float(s), float(LAMS[i]))
        rec = {
            "min_days": min_days,
            "n_raw": len(vals),
            "n_clean": len(rows),
            "best_s_km": best[1],
            "best_lambda": best[2],
            "loo_rmse": best[0],
        }
        rows_out.append(rec)
        print(
            f"  min_days={min_days}: raw={rec['n_raw']}, clean={rec['n_clean']}, "
            f"s={rec['best_s_km']:g}, λ={rec['best_lambda']:.3g}, RMSE={rec['loo_rmse']:.2f}"
        )
    (RES / "min_days_sensitivity.json").write_text(
        json.dumps({"start": START, "end": END, "results": rows_out}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("Сохранено: results/min_days_sensitivity.json")


if __name__ == "__main__":
    main()
