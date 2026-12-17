#!/usr/bin/env python3
"""H6: устойчивость рекомендуемого размещения к s, λ и составу сети.

Задача размещения зависит от координат станций и параметров (s, λ). Здесь
проверяем, насколько выбранные 5 точек меняются при:
  1) вариации s при фиксированном λ из LOO-CV;
  2) вариации λ при фиксированном s;
  3) параметрах, выбранных LOO-CV на других периодах (H1);
  4) немного другом составе сети (неделя 7–13.12, месяц декабрь).

Сравнение точек — по расстояниям до базового жадного решения (s и λ берутся из
field_latest.json, для основного декабря это s=5.75 км, λ=0.001): медиана/максимум
расстояния от новой точки до ближайшей базовой и наоборот (симметричный максимум =
Хаусдорф).

Запуск: .venv/bin/python src/sensitivity_placement.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rbf import kernel, project_km, total_variance  # noqa: E402
from run_placement import greedy_fast  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
TAG = "daily_2026-12-09_2026-12-15"
K = 5
PAD = 1.5
GRID_N = 60
CAND_STEP = 2


def load_snapshot_xy(tag: str):
    with (DATA / f"snapshot_{tag}.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    x, yk, origin = project_km(lat, lon)
    return np.column_stack([x, yk]), origin


def xy_to_latlon(pts: np.ndarray, origin) -> np.ndarray:
    lat0, lon0 = origin
    lat = lat0 + pts[:, 1] / 110.574
    lon = lon0 + pts[:, 0] / (111.320 * np.cos(np.deg2rad(lat0)))
    return np.column_stack([lat, lon])


def latlon_dist_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Матрица расстояний (len(a) × len(b)) в км (локальная равнопромежуточная)."""
    lat_ref = np.deg2rad(0.5 * (a[:, 0].mean() + b[:, 0].mean()))
    dx = (a[:, None, 1] - b[None, :, 1]) * 111.320 * np.cos(lat_ref)
    dy = (a[:, None, 0] - b[None, :, 0]) * 110.574
    return np.sqrt(dx * dx + dy * dy)


def nearest_stats(pts: np.ndarray, ref: np.ndarray) -> dict:
    """pts: M×2 (км) или lat/lon при переданной метрике (здесь — км)."""
    d = np.sqrt(((pts[:, None, :] - ref[None, :, :]) ** 2).sum(-1))
    fwd = d.min(axis=1)  # каждая новая точка -> ближайшая базовая
    bwd = d.min(axis=0)  # каждая базовая -> ближайшая новая
    return {
        "point_to_ref_median_km": float(np.median(fwd)),
        "point_to_ref_max_km": float(fwd.max()),
        "ref_covered_max_km": float(bwd.max()),
        "hausdorff_km": float(max(fwd.max(), bwd.max())),
        "points_within_2km": int((fwd <= 2.0).sum()),
        "point_to_ref_km": [float(v) for v in fwd],
    }


def main() -> None:
    field = json.loads((RES / "field_latest.json").read_text(encoding="utf-8"))
    placement = json.loads((RES / "placement_latest.json").read_text(encoding="utf-8"))
    s0 = float(field["best"]["s_km"])
    lam0 = float(field["best"]["lambda"])
    origin = placement["origin_latlon"]

    xy, _ = load_snapshot_xy(TAG)
    # проверяем, что проекция совпадает с run_placement (там origin из поля)
    x0p, y0p, origin_field = project_km(
        np.array([float(r["lat"]) for r in csv.DictReader((DATA / f"snapshot_{TAG}.csv").open(encoding="utf-8"))]),
        np.array([float(r["lon"]) for r in csv.DictReader((DATA / f"snapshot_{TAG}.csv").open(encoding="utf-8"))]),
    )
    assert np.allclose(origin, origin_field, atol=1e-12)

    pad = PAD
    xmin, xmax = xy[:, 0].min() - pad, xy[:, 0].max() + pad
    ymin, ymax = xy[:, 1].min() - pad, xy[:, 1].max() + pad
    gx = np.linspace(xmin, xmax, GRID_N)
    gy = np.linspace(ymin, ymax, GRID_N)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    cand = grid.reshape(GRID_N, GRID_N, 2)[::CAND_STEP, ::CAND_STEP].reshape(-1, 2)

    base_greedy, base_hist = greedy_fast(xy, cand, grid, s0, lam0, K)
    base_refined = np.array(placement["refined_xy"], dtype=float)
    base_ll = np.array(placement["refined_latlon"], dtype=float)
    base_stats = nearest_stats(base_greedy, base_refined)
    print(
        f"База: s={s0:g}, λ={lam0:.3g}, n={len(xy)}, k={K}; "
        f"жадный→L-BFGS-B: медиана {base_stats['point_to_ref_median_km']:.2f} км, "
        f"max {base_stats['point_to_ref_max_km']:.2f} км"
    )

    def run_config(label: str, s: float, lam: float, category: str):
        chosen, hist = greedy_fast(xy, cand, grid, s, lam, K)
        st_g = nearest_stats(chosen, base_greedy)
        st_r = nearest_stats(chosen, base_refined)
        nn_existing = np.sqrt(((chosen[:, None, :] - xy[None, :, :]) ** 2).sum(-1)).min(axis=1)
        rec = {
            "label": label,
            "category": category,
            "s_km": s,
            "lambda": lam,
            "chosen_xy": chosen.tolist(),
            "initial_sigma2": float(hist[0]),
            "final_sigma2": float(hist[-1]),
            "remaining_pct": float(100.0 * hist[-1] / hist[0]),
            "vs_base_greedy": st_g,
            "vs_base_refined": st_r,
            "min_dist_existing_km": [float(v) for v in nn_existing],
        }
        print(
            f"  {label:26s} s={s:5g} λ={lam:8.2g}: Σσ² {hist[0]:7.1f}→{hist[-1]:6.1f} "
            f"({rec['remaining_pct']:4.1f}%); к базе: медиана {st_g['point_to_ref_median_km']:.2f} км, "
            f"Хаусдорф {st_g['hausdorff_km']:.2f} км, <2 км: {st_g['points_within_2km']}/5; "
            f"до сущ. {nn_existing.min():.2f}..{nn_existing.max():.2f} км"
        )
        return rec

    results = []
    print("\nA. Вариация s (λ фиксировано):")
    for s in [2.5, 3.0, 4.0, 5.0, 5.75, 6.0, 7.0, 10.0]:
        results.append(run_config(f"s={s:g}", s, lam0, "vary_s"))

    print("\nB. Вариация λ (s фиксировано):")
    lam_values = sorted({1e-4, 3.1622776601683795e-4, 3.1622776601683794e-3, 1e-2, 3.1622776601683794e-2, 1e-1, lam0})
    for lam in lam_values:
        label = f"λ={lam:.2g} (база)" if abs(lam - lam0) <= 1e-15 else f"λ={lam:.2g}"
        results.append(run_config(label, s0, lam, "vary_lambda"))

    print("\nC. Параметры, выбранные LOO-CV на других периодах (H1):")
    for label, s, lam in [
        ("как март/июль (s=9)", 9.0, 3.1622776601683795e-6),
        ("мезомасштаб s=20", 20.0, 3.1622776601683794e-3),
        ("гладкий предел s=100", 100.0, 3.1622776601683795e-8),
    ]:
        results.append(run_config(label, s, lam, "other_period_params"))

    # ---------------- D. Другой состав сети (каждое поле со своим s, λ)
    print("\nD. Другой состав сети (каждое поле со своим s, λ):")
    set_results = []
    for tag in ["weekly_2026-12-07", "monthly_2026-12", "daily_2026-12-09_2026-12-15"]:
        xyt, orig_t = load_snapshot_xy(tag)
        # у каждого снимка своя средняя точка проекции; параметры берём из его field json
        fld = json.loads((RES / f"field_{tag}.json").read_text(encoding="utf-8"))
        st, lt = float(fld["best"]["s_km"]), float(fld["best"]["lambda"])
        # сетка строится от координат снимка (для weekly/monthly своя)
        xmin_t, xmax_t = xyt[:, 0].min() - pad, xyt[:, 0].max() + pad
        ymin_t, ymax_t = xyt[:, 1].min() - pad, xyt[:, 1].max() + pad
        gxt = np.linspace(xmin_t, xmax_t, GRID_N)
        gyt = np.linspace(ymin_t, ymax_t, GRID_N)
        GXt, GYt = np.meshgrid(gxt, gyt)
        grid_t = np.column_stack([GXt.ravel(), GYt.ravel()])
        cand_t = grid_t.reshape(GRID_N, GRID_N, 2)[::CAND_STEP, ::CAND_STEP].reshape(-1, 2)
        chosen_t, hist_t = greedy_fast(xyt, cand_t, grid_t, st, lt, K)
        chosen_ll = xy_to_latlon(chosen_t, orig_t)
        # расстояния в км между lat/lon через локальную проекцию
        d = latlon_dist_km(chosen_ll, base_ll)
        fwd = d.min(axis=1)
        bwd = d.min(axis=0)
        rec = {
            "tag": tag,
            "n": len(xyt),
            "s_km": st,
            "lambda": lt,
            "initial_sigma2": float(hist_t[0]),
            "final_sigma2": float(hist_t[-1]),
            "remaining_pct": float(100.0 * hist_t[-1] / hist_t[0]),
            "chosen_latlon": chosen_ll.tolist(),
            "vs_base_refined": {
                "point_to_ref_median_km": float(np.median(fwd)),
                "point_to_ref_max_km": float(fwd.max()),
                "ref_covered_max_km": float(bwd.max()),
                "hausdorff_km": float(max(fwd.max(), bwd.max())),
                "points_within_2km": int((fwd <= 2.0).sum()),
                "point_to_ref_km": [float(v) for v in fwd],
            },
        }
        set_results.append(rec)
        print(
            f"  {tag:34s} n={len(xyt):2d} s={st:g} λ={lt:.3g}: "
            f"Σσ² {hist_t[0]:7.1f}→{hist_t[-1]:6.1f} ({rec['remaining_pct']:4.1f}%); "
            f"к базе: медиана {np.median(fwd):.2f}, max {fwd.max():.2f}, "
            f"покрытие базы max {bwd.max():.2f} км"
        )

    out = {
        "base": {
            "tag": TAG,
            "n": len(xy),
            "s_km": s0,
            "lambda": lam0,
            "k": K,
            "base_greedy_xy": base_greedy.tolist(),
            "base_refined_xy": base_refined.tolist(),
            "base_refined_latlon": base_ll.tolist(),
            "greedy_to_refined": base_stats,
        },
        "parameter_sensitivity": results,
        "station_set_sensitivity": set_results,
    }
    (RES / "placement_sensitivity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\nСохранено: results/placement_sensitivity.json")


if __name__ == "__main__":
    main()
