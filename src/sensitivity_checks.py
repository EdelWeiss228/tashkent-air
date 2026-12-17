#!/usr/bin/env python3
"""H4/H5: проверки выброса, дубля координат и чувствительности к границе домена.

H4:
- насколько `Country House` далёк от сети и какой у него вес ядра при s=5;
- ошибка предсказания в точке Country House по городскому полю;
- как меняется LOO RMSE, если включить Country House;
- как меняется обусловленность Φ, если не объединить дубль 110 school.

H5:
- жадное размещение k=5 при отступах сетки pad = 0, 0.5, 1.5, 2.5, 4.0 км;
- сравнение выбранных точек и значения Σσ² на общей референсной сетке pad=1.5.

Запуск: .venv/bin/python src/sensitivity_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_field as rf  # noqa: E402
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

    # ---------------- H5: pad sensitivity ----------------
    print("\nH5: чувствительность к отступу сетки (k=5, greedy):")
    # референсная сетка pad=1.5 для сравнения дизайнов
    def make_grid(pad):
        gx = np.linspace(xy[:, 0].min() - pad, xy[:, 0].max() + pad, 60)
        gy = np.linspace(xy[:, 1].min() - pad, xy[:, 1].max() + pad, 60)
        GX, GY = np.meshgrid(gx, gy)
        g = np.column_stack([GX.ravel(), GY.ravel()])
        c = g.reshape(60, 60, 2)[::2, ::2].reshape(-1, 2)
        return g, c

    ref_grid, _ = make_grid(PAD0)
    pads = [0.0, 0.5, 1.5, 2.5, 4.0]
    results = []
    base_chosen = None
    for pad in pads:
        grid, cand = make_grid(pad)
        chosen, hist = greedy_fast(xy, cand, grid, S, LAM, 5)
        if abs(pad - PAD0) < 1e-12:
            base_chosen = chosen.copy()
        var_ref = total_variance(np.vstack([xy, chosen]), ref_grid, S, LAM)
        var_ref_initial = total_variance(xy, ref_grid, S, LAM)
        results.append(
            {
                "pad_km": pad,
                "grid_initial_sigma2": float(hist[0]),
                "grid_final_sigma2": float(hist[-1]),
                "frac_remaining": float(hist[-1] / hist[0]),
                "sigma2_on_ref_grid": float(var_ref),
                "sigma2_ref_initial": float(var_ref_initial),
                "chosen_xy": chosen.tolist(),
                "history": hist.tolist(),
            }
        )
        print(
            f"  pad={pad:3.1f} км: Σσ²(своя сетка) {hist[0]:.1f}→{hist[-1]:.1f} "
            f"({100 * hist[-1] / hist[0]:.1f}% осталось); на общей сетке {var_ref:.2f} "
            f"(старт {var_ref_initial:.2f})"
        )

    # сравнение с базовым pad=1.5
    print("\n  Отличие выбранных точек от pad=1.5 (ближайшее расстояние, км):")
    for r in results:
        pts = np.array(r["chosen_xy"])
        dd = np.sqrt(((pts[:, None, :] - base_chosen[None, :, :]) ** 2).sum(-1)).min(axis=1)
        r["min_dist_to_pad1.5_pts_km"] = dd.tolist()
        r["max_dist_to_pad1.5_pts_km"] = float(dd.max())
        print(
            f"  pad={r['pad_km']:3.1f}: {[round(float(v), 2) for v in dd]} "
            f"(median {np.median(dd):.2f}, max {dd.max():.2f})"
        )
        print(
            "    координаты x,y:",
            [[round(float(a), 2), round(float(b), 2)] for a, b in pts],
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
        "pad_sensitivity": results,
    }
    (RES / "sensitivity_checks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\nСохранено: results/sensitivity_checks.json")


if __name__ == "__main__":
    main()
