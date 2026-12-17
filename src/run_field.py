#!/usr/bin/env python3
"""Задача 1: восстановление поля PM2.5 RBF + Тихонов + LOO-CV.

Запуск:
  python src/run_field.py --source monthly            # лучший месяц по покрытию
  python src/run_field.py --source monthly --period 2026-12
  python src/run_field.py --source daily --start 2026-12-09 --end 2026-12-15
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rbf import (  # noqa: E402
    kernel,
    loo_idw,
    loo_mean,
    loo_tikhonov,
    metrics,
    project_km,
    solve_tikhonov_normal,
    solve_tikhonov_qr,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"
RES = ROOT / "results"

# Станции за пределами городской области (Country House, 16.5 км от сети,
# долгота 69.61) не используем в городской карте.
EXCLUDE_SLUGS = {"country-house"}


def clean_snapshot(vals: dict[str, float], stations: dict[str, dict]):
    """Убирает выбросы и объединяет станции с совпадающими координатами.

    Возвращает (rows, merged, excluded). Если несколько датчиков стоят в одной
    точке, их значения усредняются — иначе в Φ появляются одинаковые строки.
    """
    groups: dict[tuple[float, float], list[tuple[str, float]]] = {}
    excluded: list[str] = []
    for slug, v in vals.items():
        if slug not in stations or not np.isfinite(v):
            continue
        if slug in EXCLUDE_SLUGS:
            excluded.append(slug)
            continue
        st = stations[slug]
        key = (round(st["lat"], 5), round(st["lon"], 5))
        groups.setdefault(key, []).append((slug, float(v)))

    rows = []
    merged: list[dict] = []
    for key, items in groups.items():
        lat, lon = key
        items.sort()
        names = list(dict.fromkeys(stations[s]["name"] for s, _ in items))
        slugs = [s for s, _ in items]
        vals_i = [v for _, v in items]
        if len(items) > 1:
            merged.append({"lat": lat, "lon": lon, "slugs": slugs, "values": vals_i})
        rows.append(
            {
                "slug": "+".join(slugs),
                "name": " / ".join(names),
                "lat": lat,
                "lon": lon,
                "pm25": float(np.mean(vals_i)),
            }
        )
    rows.sort(key=lambda r: r["slug"])
    return rows, merged, excluded


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_stations() -> dict[str, dict]:
    out = {}
    for r in read_csv(DATA / "stations.csv"):
        out[r["slug"]] = {
            "name": r["name"],
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "contributors": r.get("contributors", ""),
        }
    return out


def load_measurements(name: str) -> dict[str, dict[str, float]]:
    """name: hourly|daily|monthly -> {slug: {ts: pm25}}"""
    out: dict[str, dict[str, float]] = {}
    for r in read_csv(DATA / f"{name}.csv"):
        v = r.get("pm25")
        if v in (None, ""):
            continue
        out.setdefault(r["slug"], {})[r["ts"]] = float(v)
    return out


def snapshot_monthly(month: str | None):
    meas = load_measurements("monthly")
    if month is None:
        cov = {}
        for slug, d in meas.items():
            for ts in d:
                cov[ts[:7]] = cov.get(ts[:7], 0) + 1
        month = max(cov, key=lambda k: (cov[k], k))
        print(f"[monthly] выбран месяц с макс. покрытием: {month} ({cov[month]} станций)")
    vals = {slug: d[month + "-01T00:00:00.000Z"] for slug, d in meas.items() if any(k.startswith(month) for k in d)}
    # ключи могут быть с разным временем — берём по префиксу
    vals = {}
    for slug, d in meas.items():
        for ts, v in d.items():
            if ts.startswith(month):
                vals[slug] = v
                break
    return month, vals


def snapshot_daily(start: str | None, end: str | None, min_days: int):
    meas = load_measurements("daily")
    all_dates = sorted({ts[:10] for d in meas.values() for ts in d})
    if start is None or end is None:
        # последние 7 дат с данными
        dates = all_dates[-7:]
        start, end = dates[0], dates[-1]
    dates = [d for d in all_dates if start <= d <= end]
    vals, counts = {}, {}
    for slug, d in meas.items():
        xs = [d[ts] for ts in d if ts[:10] in dates]
        counts[slug] = len(xs)
        if len(xs) >= min_days:
            vals[slug] = float(np.mean(xs))
    print(f"[daily] окно {start}..{end}: {len(dates)} дней, станций с >= {min_days} днями: {len(vals)}")
    return f"{start}_{end}", vals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["monthly", "daily"], default="monthly")
    ap.add_argument("--period", default=None, help="YYYY-MM для monthly")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--min-days", type=int, default=4)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    stations = load_stations()
    if args.source == "monthly":
        tag, vals = snapshot_monthly(args.period)
    else:
        tag, vals = snapshot_daily(args.start, args.end, args.min_days)
    tag = args.tag or f"{args.source}_{tag}"

    rows, merged, excluded = clean_snapshot(vals, stations)
    print(f"Снимок {tag}: исходно станций {len(vals)}; после чистки {len(rows)}")
    if merged:
        print(f"  объединены дубли координат: {merged}")
    if excluded:
        print(f"  исключены выбросы вне города: {excluded}")
    if len(rows) < 5:
        raise SystemExit("слишком мало станций с данными")

    slugs = [r["slug"] for r in rows]
    lat = np.array([r["lat"] for r in rows])
    lon = np.array([r["lon"] for r in rows])
    y = np.array([r["pm25"] for r in rows], dtype=float)
    x, yk, origin = project_km(lat, lon)
    xy = np.column_stack([x, yk])
    n = len(y)
    print(f"PM2.5: min={y.min():.1f} mean={y.mean():.1f} max={y.max():.1f} мкг/м³")

    # ------------------------------------------------ SVD и обусловленность
    s_grid = np.array(
        [
            1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 5.75, 6.0,
            6.25, 6.5, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0,
            40.0, 50.0, 75.0, 100.0,
        ]
    )
    lams = np.concatenate([[0.0], np.logspace(-8, 2, 41)])
    sv_table = []
    Phi_full = {}
    for s in s_grid:
        Phi = kernel(xy, xy, float(s))
        Phi_full[float(s)] = Phi
        sv = np.linalg.svd(Phi, compute_uv=False)
        sv_table.append(
            {
                "s_km": float(s),
                "cond_phi": float(sv[0] / sv[-1]),
                "cond_normal_eq": float((sv[0] / sv[-1]) ** 2),
                "sigma_min": float(sv[-1]),
                "rank_1e-12": int((sv > 1e-12 * sv[0]).sum()),
            }
        )
        print(f"SVD s={s:>4}: cond(Φ)={sv[0] / sv[-1]:.2e}, rank@1e-12={sv_table[-1]['rank_1e-12']}/{n}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for s in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]:
        sv = np.linalg.svd(Phi_full[s], compute_uv=False)
        ax.semilogy(np.arange(1, n + 1), sv / sv[0], marker="o", ms=3, label=f"s={s:g} km")
    ax.set_xlabel("Номер сингулярного числа")
    ax.set_ylabel("σ_i / σ_max")
    ax.set_title(f"Спектр матрицы Φ (n={n} станций, {tag})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "cond_spectrum.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------ LOO-CV по s и λ
    rmse_grid = np.zeros((len(s_grid), len(lams)))
    for i, s in enumerate(s_grid):
        rmse_grid[i] = loo_tikhonov(Phi_full[float(s)], y, lams)
    best_idx = np.unravel_index(np.nanargmin(rmse_grid), rmse_grid.shape)
    s_best = float(s_grid[best_idx[0]])
    lam_best = float(lams[best_idx[1]])
    rmse_best = float(rmse_grid[best_idx])
    print(f"Лучшие параметры по LOO-CV: s={s_best} км, λ={lam_best:.3g}, RMSE={rmse_best:.2f} мкг/м³")

    # ------------------------------------------------ сравнение методов
    Phi_best = Phi_full[s_best]
    lam_rmse, lam_preds = loo_tikhonov(Phi_best, y, np.array([lam_best]), return_preds=True)
    lam_pred = lam_preds[:, 0]
    idw_rmse, idw_pred = loo_idw(xy, y, power=2.0)
    idw1_rmse, _ = loo_idw(xy, y, power=1.0)
    idw3_rmse, _ = loo_idw(xy, y, power=3.0)
    mean_rmse = loo_mean(y)
    zero_col = lams == 0
    best_zero = float(np.nanmin(rmse_grid[:, zero_col])) if zero_col.any() else float("nan")
    zero_at_best_s = (
        float(rmse_grid[best_idx[0], zero_col][0]) if zero_col.any() else float("nan")
    )
    methods = [
        {"method": f"Tikhonov (s={s_best:g}, λ={lam_best:.3g})", "loo_rmse": rmse_best, **metrics(y, lam_pred)},
        {"method": f"RBF λ=0 при s={s_best:g} (без регуляризации)", "loo_rmse": zero_at_best_s},
        {"method": "RBF λ=0 (лучшее s на всей сетке, псевдообратная)", "loo_rmse": best_zero},
        {"method": "IDW p=1", "loo_rmse": idw1_rmse},
        {"method": "IDW p=2", "loo_rmse": idw_rmse},
        {"method": "IDW p=3", "loo_rmse": idw3_rmse},
        {"method": "Среднее по другим станциям (baseline)", "loo_rmse": mean_rmse},
    ]
    print("Сравнение LOO RMSE:")
    for m in methods:
        print(f"  {m['method']:<55} {m['loo_rmse']:.2f}")

    # QR vs нормальные уравнения
    w_qr = solve_tikhonov_qr(Phi_best, y, lam_best)
    w_ne = solve_tikhonov_normal(Phi_best, y, lam_best)
    rel_w = float(np.linalg.norm(w_qr - w_ne) / np.linalg.norm(w_qr))
    w0_qr = solve_tikhonov_qr(Phi_best, y, 0.0)
    try:
        w0_ne = solve_tikhonov_normal(Phi_best, y, 0.0)
        rel_w0 = float(np.linalg.norm(w0_qr - w0_ne) / max(np.linalg.norm(w0_qr), 1e-300))
    except np.linalg.LinAlgError:
        rel_w0 = float("inf")
    print(f"Относительная разница весов QR vs нормальные уравнения: λ={lam_best:.3g}: {rel_w:.2e}; λ=0: {rel_w0:.2e}")

    # ------------------------------------------------ графики
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(
        np.log10(rmse_grid),
        aspect="auto",
        origin="lower",
        extent=[0, len(lams) - 1, 0, len(s_grid) - 1],
    )
    ax.set_xticks(range(0, len(lams), 5))
    ax.set_xticklabels([f"{l:.0e}" if l > 0 else "0" for l in lams[::5]], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(s_grid)))
    ax.set_yticklabels([f"{s:g}" for s in s_grid])
    ax.set_xlabel("λ")
    ax.set_ylabel("s, км")
    ax.set_title(f"LOO-CV RMSE (мкг/м³): минимум {rmse_best:.2f} при s={s_best:g}, λ={lam_best:.2g}")
    fig.colorbar(im, ax=ax, label="log10(RMSE)")
    fig.tight_layout()
    fig.savefig(FIG / "loo_heatmap.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, pred, title in (
        (axes[0], lam_pred, f"Tikhonov LOO (s={s_best:g} км, λ={lam_best:.2g})"),
        (axes[1], idw_pred, "IDW p=2 LOO"),
    ):
        ax.scatter(y, pred, c="#1f77b4", alpha=0.8)
        lim = [min(y.min(), pred.min()) * 0.9, max(y.max(), pred.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Наблюдение PM2.5, мкг/м³")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("LOO-прогноз, мкг/м³")
    fig.tight_layout()
    fig.savefig(FIG / "loo_obs_vs_pred.png", dpi=130)
    plt.close(fig)

    # ------------------------------------------------ карта поля
    pad = 1.0
    xmin, xmax = xy[:, 0].min() - pad, xy[:, 0].max() + pad
    ymin, ymax = xy[:, 1].min() - pad, xy[:, 1].max() + pad
    gx = np.linspace(xmin, xmax, 140)
    gy = np.linspace(ymin, ymax, 140)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    w = solve_tikhonov_qr(Phi_best, y, lam_best)
    fgrid = (kernel(grid, xy, s_best) @ w).reshape(GX.shape)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    levels = 18
    cf = ax.contourf(GX, GY, fgrid, levels=levels, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="PM2.5, мкг/м³")
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=y, cmap="viridis", edgecolor="k", s=55, zorder=3)
    fig.colorbar(sc, ax=ax, label="PM2.5 на станциях", fraction=0.046, pad=0.04)
    ax.set_xlabel("x, км (от центра проекции)")
    ax.set_ylabel("y, км")
    ax.set_title(f"RBF-поле PM2.5, {tag}\ns={s_best:g} км, λ={lam_best:.3g}, LOO RMSE={rmse_best:.2f}")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG / "map_field_pm25.png", dpi=130)
    plt.close(fig)

    # поле неопределённости (для текущей сети)
    var = 1.0 - np.einsum(
        "ij,ij->i",
        kernel(grid, xy, s_best),
        np.linalg.solve(Phi_best + lam_best * np.eye(n), kernel(grid, xy, s_best).T).T,
    )
    fig, ax = plt.subplots(figsize=(8.5, 7))
    cf = ax.contourf(GX, GY, var.reshape(GX.shape), levels=18, cmap="magma")
    fig.colorbar(cf, ax=ax, label="σ²(x)")
    ax.scatter(xy[:, 0], xy[:, 1], c="white", edgecolor="k", s=45, zorder=3)
    ax.set_title(f"Априорная дисперсия σ²(x) при текущей сети\ns={s_best:g} км, λ={lam_best:.3g}, Σσ²={var.sum():.1f} (точек сетки {len(grid)})")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG / "map_variance_base.png", dpi=130)
    plt.close(fig)

    # снимок сохраняем отдельным CSV, чтобы размещение датчиков использовало ровно его
    snap_path = DATA / f"snapshot_{tag}.csv"
    with snap_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "name", "lat", "lon", "pm25"])
        w.writeheader()
        for row in rows:
            w.writerow(row)

    # ------------------------------------------------ сохранение
    res = {
        "tag": tag,
        "source": args.source,
        "period": tag.split("_", 1)[1],
        "n_stations": int(n),
        "slugs": slugs,
        "merged_duplicates": merged,
        "excluded_outliers": excluded,
        "origin_latlon": list(origin),
        "pm25_summary": {
            "min": float(y.min()),
            "mean": float(y.mean()),
            "max": float(y.max()),
        },
        "s_grid": s_grid.tolist(),
        "lams": lams.tolist(),
        "svd_table": sv_table,
        "best": {"s_km": s_best, "lambda": lam_best, "loo_rmse": rmse_best},
        "methods": methods,
        "qr_vs_normal_rel_w": {"best_lam": rel_w, "zero_lam": rel_w0},
        "total_variance_base": float(var.sum()),
        "grid_summary": {"n_cells": int(len(grid))},
    }
    (RES / f"field_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (RES / "field_latest.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Сохранено: results/field_{tag}.json, figures/*.png")


if __name__ == "__main__":
    main()
