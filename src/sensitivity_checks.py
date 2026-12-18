#!/usr/bin/env python3
"""H4/H5: проверки выброса, дубля координат и чувствительности к границе домена.

H4:
- насколько `Country House` далёк от сети и какой у него вес ядра при s=5;
- ошибка предсказания в точке Country House по городскому полю;
- как меняется LOO RMSE, если включить Country House;
- как меняется обусловленность Φ, если не объединить дубль 110 school.

H5:
- сравнение городского полигона с прямоугольными доменами bbox + pad
  (80×80, k=5, greedy);
- сколько выбранных точек лежит вне города и значение Σσ² на общей городской
  сетке.

Запуск: .venv/bin/python src/sensitivity_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_field as rf  # noqa: E402
from domain import build_domain, points_in_polygons  # noqa: E402
from rbf import (  # noqa: E402
    kernel,
    loo_tikhonov,
    project_km,
    solve_tikhonov_qr,
    total_variance,
)
from run_placement import greedy_fast  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

START, END = "2026-12-09", "2026-12-15"
PAD0 = 1.5


def main() -> None:
    RES.mkdir(exist_ok=True)
    field = json.loads((RES / "field_latest.json").read_text(encoding="utf-8"))
    S = float(field["best"]["s_km"])
    LAM = float(field["best"]["lambda"])
    stations = rf.load_stations()
    meas = rf.load_measurements("daily")
    vals = {}
    for slug, d in meas.items():
        xs = [v for ts, v in d.items() if START <= ts[:10] <= END]
        if len(xs) >= 4:
            vals[slug] = float(np.mean(xs))
    rows, merged, excluded = rf.clean_snapshot(vals, stations)
    lat = np.array([r["lat"] for r in rows])
    lon = np.array([r["lon"] for r in rows])
    y = np.array([r["pm25"] for r in rows])
    x, yk, origin = project_km(lat, lon)
    xy = np.column_stack([x, yk])
    n = len(y)
    lat0, lon0 = origin
    print(f"Снимок {START}..{END}: n={n}, s={S}, λ={LAM:.5g}")

    # ---------------- H4.1: Country House ----------------
    lat_c, lon_c = stations["country-house"]["lat"], stations["country-house"]["lon"]
    xc = (lon_c - lon0) * 111.320 * np.cos(np.deg2rad(lat0))
    yc = (lat_c - lat0) * 110.574
    xy_c = np.array([xc, yc])
    y_c = vals["country-house"]
    d_city = np.sqrt(((xy - xy_c) ** 2).sum(axis=1))
    k_weights = np.exp(-(d_city**2) / (2 * S * S))
    nearest_i = int(np.argmin(d_city))
    print("\nH4.1 Country House:")
    print(f"  PM2.5 за неделю = {y_c:.2f} (среднее по городу {y.mean():.2f})")
    print(f"  ближайшая станция: {rows[nearest_i]['name']} на {d_city[nearest_i]:.2f} км")
    print(f"  вес ядра к ближайшей: {k_weights[nearest_i]:.5f}; сумма весов ко всем: {k_weights.sum():.5f}")

    Phi = kernel(xy, xy, S)
    w = solve_tikhonov_qr(Phi, y, LAM)
    kx_c = kernel(xy_c[None, :], xy, S)[0]
    f_c = float(kx_c @ w)
    rmse_city, preds_city = loo_tikhonov(Phi, y, np.array([LAM]), return_preds=True)
    print(f"  прогноз городского поля в точке Country House: {f_c:.2f}; ошибка {f_c - y_c:+.2f}")

    # включаем Country House в сеть и считаем LOO
    xy_in = np.vstack([xy, xy_c])
    y_in = np.append(y, y_c)
    Phi_in = kernel(xy_in, xy_in, S)
    rmse_in, preds_in = loo_tikhonov(Phi_in, y_in, np.array([LAM]), return_preds=True)
    err_c = float(preds_in[-1, 0] - y_in[-1])
    print(f"  LOO RMSE без Country House: {rmse_city[0]:.2f}; с ним: {rmse_in[0]:.2f}")
    print(f"  LOO-прогноз Country House: {preds_in[-1, 0]:.2f}, ошибка {err_c:+.2f}")

    # ---------------- H4.2: дубль координат ----------------
    rows_unmerged = []
    for slug, v in vals.items():
        if slug == "country-house" or slug not in stations:
            continue
        st = stations[slug]
        rows_unmerged.append(
            {"slug": slug, "lat": st["lat"], "lon": st["lon"], "pm25": float(v)}
        )
    lat_u = np.array([r["lat"] for r in rows_unmerged])
    lon_u = np.array([r["lon"] for r in rows_unmerged])
    y_u = np.array([r["pm25"] for r in rows_unmerged])
    xu, yku, _ = project_km(lat_u, lon_u)
    xy_u = np.column_stack([xu, yku])
    Phi_u = kernel(xy_u, xy_u, S)
    sv_u = np.linalg.svd(Phi_u, compute_uv=False)
    sv_m = np.linalg.svd(Phi, compute_uv=False)
    rank_u = int(np.linalg.matrix_rank(Phi_u))
    rank_m = int(np.linalg.matrix_rank(Phi))
    print("\nH4.2 Дубль координат (без объединения):")
    print(f"  n={len(rows_unmerged)}, rank(Φ)={rank_u}/{len(rows_unmerged)} "
          f"(дефицит {len(rows_unmerged) - rank_u}); merged: rank={rank_m}/{n} "
          f"(дефицит {n - rank_m})")
    print(f"  σ_min merged={sv_m[-1]:.3e}, cond={sv_m[0] / sv_m[-1]:.3e}")
    print(f"  σ_min unmerged={sv_u[-1]:.3e}, σ_{len(rows_unmerged)-1}={sv_u[-2]:.3e}, cond={sv_u[0] / sv_u[-1]:.3e}")
    # значения пары
    v1 = vals["110-school"]
    v2 = vals["110-school_2"]
    print(f"  110 school={v1:.2f}, 110 school_2={v2:.2f}, разница={v1 - v2:+.2f}, отношение={v1 / v2:.2f}")
    rmse_u, preds_u = loo_tikhonov(Phi_u, y_u, np.array([LAM]), return_preds=True)
    i1 = next(i for i, r in enumerate(rows_unmerged) if r["slug"] == "110-school")
    i2 = next(i for i, r in enumerate(rows_unmerged) if r["slug"] == "110-school_2")
    print(
        f"  LOO unmerged RMSE={rmse_u[0]:.2f}; ошибки дублей: "
        f"school={preds_u[i1, 0] - y_u[i1]:+.2f}, school_2={preds_u[i2, 0] - y_u[i2]:+.2f}"
    )

    # ---------------- H5: форма домена ----------------
    print("\nH5: полигон Ташкента vs прямоугольник bbox + pad (k=5, greedy):")
    city = build_domain(xy, origin, kind="city")
    ref_grid = city["grid"]
    ref_polygons = city["polygons_xy"]
    base_chosen, base_hist = greedy_fast(xy, city["candidates"], ref_grid, S, LAM, 5)
    var_ref_initial = total_variance(xy, ref_grid, S, LAM)
    base_var_ref = total_variance(np.vstack([xy, base_chosen]), ref_grid, S, LAM)

    def hausdorff(a: np.ndarray, b: np.ndarray) -> float:
        d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
        return float(max(d.min(axis=1).max(), d.min(axis=0).max()))

    results = [
        {
            "domain": "city",
            "pad_km": None,
            "grid_initial_sigma2": float(base_hist[0]),
            "grid_final_sigma2": float(base_hist[-1]),
            "frac_remaining": float(base_hist[-1] / base_hist[0]),
            "sigma2_on_city_grid": float(base_var_ref),
            "sigma2_city_initial": float(var_ref_initial),
            "hausdorff_to_city_km": 0.0,
            "max_dist_to_city_pts_km": 0.0,
            "chosen_xy": base_chosen.tolist(),
            "history": base_hist.tolist(),
            "inside_city": int(len(base_chosen)),
        }
    ]
    print(
        f"  город (полигон): Σσ²(своя сетка) {base_hist[0]:.1f}→{base_hist[-1]:.1f} "
        f"({100 * base_hist[-1] / base_hist[0]:.1f}% осталось); на городской сетке {base_var_ref:.2f}"
    )

    for pad in [0.0, 0.5, 1.5, 2.5, 4.0]:
        d = build_domain(
            xy, origin, kind="rect", grid_n=80, cand_step=2, pad_km=pad
        )
        chosen, hist = greedy_fast(xy, d["candidates"], d["grid"], S, LAM, 5)
        var_ref = total_variance(np.vstack([xy, chosen]), ref_grid, S, LAM)
        dd = np.sqrt(((chosen[:, None, :] - base_chosen[None, :, :]) ** 2).sum(-1)).min(axis=1)
        rec = {
            "domain": "rect",
            "pad_km": pad,
            "grid_initial_sigma2": float(hist[0]),
            "grid_final_sigma2": float(hist[-1]),
            "frac_remaining": float(hist[-1] / hist[0]),
            "sigma2_on_city_grid": float(var_ref),
            "sigma2_city_initial": float(var_ref_initial),
            "hausdorff_to_city_km": hausdorff(chosen, base_chosen),
            "max_dist_to_city_pts_km": float(dd.max()),
            "chosen_xy": chosen.tolist(),
            "history": hist.tolist(),
            "inside_city": int(points_in_polygons(chosen, ref_polygons).sum()),
        }
        results.append(rec)
        print(
            f"  rect pad={pad:3.1f}: Σσ²(своя сетка) {hist[0]:.1f}→{hist[-1]:.1f} "
            f"({100 * hist[-1] / hist[0]:.1f}% осталось); на городской сетке {var_ref:.2f}; "
            f"Хаусдорф к городу {rec['hausdorff_to_city_km']:.2f} км; "
            f"внутри города {rec['inside_city']}/5"
        )

    out = {
        "start": START,
        "end": END,
        "s_km": S,
        "lambda": LAM,
        "country_house": {
            "value": float(y_c),
            "city_mean": float(y.mean()),
            "nearest_name": rows[nearest_i]["name"],
            "nearest_dist_km": float(d_city[nearest_i]),
            "max_kernel_weight": float(k_weights[nearest_i]),
            "sum_kernel_weights": float(k_weights.sum()),
            "city_field_prediction": f_c,
            "city_field_error": float(f_c - y_c),
            "loo_rmse_city_only": float(rmse_city[0]),
            "loo_rmse_with_outlier": float(rmse_in[0]),
            "loo_pred_outlier": float(preds_in[-1, 0]),
            "loo_err_outlier": err_c,
        },
        "duplicate": {
            "n_merged": n,
            "n_unmerged": len(rows_unmerged),
            "rank_unmerged": rank_u,
            "rank_merged": rank_m,
            "deficiency_unmerged": len(rows_unmerged) - rank_u,
            "deficiency_merged": n - rank_m,
            "sv_min_merged": float(sv_m[-1]),
            "cond_merged": float(sv_m[0] / sv_m[-1]),
            "sv_min_unmerged": float(sv_u[-1]),
            "cond_unmerged": float(sv_u[0] / sv_u[-1]),
            "values_110_school": [v1, v2],
            "loo_rmse_unmerged": float(rmse_u[0]),
            "loo_err_school": float(preds_u[i1, 0] - y_u[i1]),
            "loo_err_school_2": float(preds_u[i2, 0] - y_u[i2]),
        },
        "domain_sensitivity": results,
    }
    (RES / "sensitivity_checks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\nСохранено: results/sensitivity_checks.json")


if __name__ == "__main__":
    main()
