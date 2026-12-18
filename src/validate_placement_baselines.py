#!/usr/bin/env python3
"""H2b: корректная валидация размещения по целевой функции.

Сравниваем Σσ² после k жадных точек с распределением Σσ² для k случайно
выбранных кандидатов из той же сетки (300 повторов на каждое k).
Это проверяет, что жадный выбор действительно даёт выигрыш по целевой функции,
а не просто «красиво выглядит на карте».

Запуск: .venv/bin/python src/validate_placement_baselines.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domain import build_domain  # noqa: E402
from rbf import kernel, project_km  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"


def main() -> None:
    field = json.loads((RES / "field_latest.json").read_text(encoding="utf-8"))
    placement = json.loads((RES / "placement_latest.json").read_text(encoding="utf-8"))
    tag = field["tag"]
    s = float(field["best"]["s_km"])
    lam = float(field["best"]["lambda"])
    rows = list(csv.DictReader((DATA / f"snapshot_{tag}.csv").open(encoding="utf-8")))
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    x, yk, origin = project_km(lat, lon)
    xy = np.column_stack([x, yk])
    n = len(xy)

    domain = build_domain(xy, origin, kind="city")
    grid = domain["grid"]
    cand = domain["candidates"]
    M = len(grid)
    C = len(cand)
    print(f"H2b: n={n}, s={s:g}, λ={lam:.3g}, grid={M}, candidates={C} (полигон)")

    # Все попарные ядра и ядра до сетки — один раз
    Kxx = kernel(xy, xy, s)
    Kxc = kernel(xy, cand, s)
    Kcc = kernel(cand, cand, s)
    Bx = kernel(xy, grid, s)
    Hc = kernel(cand, grid, s)
    eye_n = np.eye(n)

    def total_var_after(indices: np.ndarray) -> float:
        if len(indices) == 0:
            A = Kxx + lam * eye_n
            B = Bx
        else:
            A = np.block(
                [
                    [Kxx + lam * eye_n, Kxc[:, indices]],
                    [
                        Kxc[:, indices].T,
                        Kcc[np.ix_(indices, indices)] + lam * np.eye(len(indices)),
                    ],
                ]
            )
            B = np.vstack([Bx, Hc[indices]])
        cf = cho_factor(A, lower=True)
        v = cho_solve(cf, B)
        return float(M - np.sum(B * v))

    v0 = total_var_after(np.array([], dtype=int))
    hist = np.array(placement["greedy_history"])
    print(f"Σσ²(0) = {v0:.2f}; greedy history[0] = {hist[0]:.2f}")

    rng = np.random.default_rng(42)
    n_rep = 300
    result = {
        "tag": tag,
        "s_km": s,
        "lambda": lam,
        "n_rep": n_rep,
        "domain": {
            "kind": "city",
            "grid_n": int(domain["grid_n"]),
            "inside_points": int(domain["mask"].sum()),
            "candidates": int(C),
        },
        "by_k": {},
    }
    ks = [1, 3, 5, 10]
    for k in ks:
        vals = np.array(
            [total_var_after(rng.choice(C, size=k, replace=False)) for _ in range(n_rep)]
        )
        greedy_val = float(hist[k])
        # доля случайных размещений, которые хуже (Σσ² больше) жадного
        percentile = float((vals > greedy_val).mean() * 100.0)
        result["by_k"][str(k)] = {
            "greedy_sigma2": greedy_val,
            "random_mean": float(vals.mean()),
            "random_median": float(np.median(vals)),
            "random_p5": float(np.percentile(vals, 5)),
            "random_best": float(vals.min()),
            "random_worst": float(vals.max()),
            "greedy_better_than_random_pct": percentile,
            "improvement_vs_random_mean_pct": float(
                100.0 * (vals.mean() - greedy_val) / vals.mean()
            ),
        }
        print(
            f"k={k:2d}: greedy Σσ²={greedy_val:6.2f} | random mean={vals.mean():6.2f}, "
            f"median={np.median(vals):6.2f}, p5(best)={np.percentile(vals, 5):6.2f}, "
            f"min={vals.min():6.2f} | greedy лучше {percentile:.1f}% случайных, "
            f"выигрыш к среднему {100.0 * (vals.mean() - greedy_val) / vals.mean():.1f}%"
        )

    # Уточнённые L-BFGS-B 5 точек
    ref = float(placement["refine_obj_after"])
    r5 = result["by_k"]["5"]
    result["refined_k5"] = {
        "sigma2": ref,
        "greedy_sigma2": r5["greedy_sigma2"],
        "improvement_over_greedy_pct": float(
            100.0 * (r5["greedy_sigma2"] - ref) / r5["greedy_sigma2"]
        ),
    }
    print(
        f"L-BFGS-B k=5: Σσ²={ref:.2f} (улучшение к жадному {result['refined_k5']['improvement_over_greedy_pct']:.1f}%)"
    )

    (RES / "placement_baselines.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("Сохранено: results/placement_baselines.json")


if __name__ == "__main__":
    main()
