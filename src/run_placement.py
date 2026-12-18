#!/usr/bin/env python3
"""Задача 2: оптимальное размещение k новых датчиков.

Жадный алгоритм по суммарной дисперсии σ²(x) на сетке внутри границ города
Ташкента (OSM relation 2216724) + уточнение координат L-BFGS-B с аналитическим
градиентом. Для сравнения сохранён режим прямоугольного домена bbox + pad.

Формула прироста при добавлении кандидата c к дизайну D
(A = K_DD + λI, B = K_DG, h_c = k(c, G), b_c = k(D, c)):

    ||h_c - (A^{-1} b_c)^T B||² / (1 + λ - b_c^T A^{-1} b_c).

Запуск:
  .venv/bin/python src/run_placement.py --k 10 --domain city
  .venv/bin/python src/run_placement.py --k 10 --domain rect --pad 1.5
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
from scipy.linalg import cho_factor, cho_solve  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domain import build_domain, points_in_polygons  # noqa: E402
from rbf import (  # noqa: E402
    kernel,
    project_km,
    total_variance,
    total_variance_and_grad,
    variance_field,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"


def load_snapshot(tag: str):
    path = DATA / f"snapshot_{tag}.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    y = np.array([float(r["pm25"]) for r in rows])
    x, yk, origin = project_km(lat, lon)
    return np.column_stack([x, yk]), y, lat, lon, origin, rows


def greedy_fast(
    stations_xy: np.ndarray,
    candidates_xy: np.ndarray,
    grid_xy: np.ndarray,
    s: float,
    lam: float,
    k_max: int,
):
    """Точный жадный выбор по total variance с пересчётом на каждом шаге."""
    design = stations_xy.copy()
    avail = candidates_xy.copy()
    M = len(grid_xy)
    chosen = []

    A = kernel(design, design, s) + lam * np.eye(len(design))
    B = kernel(design, grid_xy, s)  # n × M
    cf = cho_factor(A, lower=True)
    v0 = cho_solve(cf, B)  # n × M
    base_var = float(M - np.sum(B * v0))
    history = [base_var]

    for step in range(k_max):
        if len(avail) == 0:
            break
        Kdc = kernel(design, avail, s)
        H = kernel(avail, grid_xy, s)
        Q = cho_solve(cf, Kdc)  # n × C
        sden = 1.0 + lam - np.sum(Kdc * Q, axis=0)  # C
        diff = H - Q.T @ B  # C × M
        dec = np.sum(diff * diff, axis=1) / sden
        best = int(np.argmax(dec))
        chosen.append(avail[best].copy())
        history.append(history[-1] - float(dec[best]))
        design = np.vstack([design, avail[best]])
        avail = np.delete(avail, best, axis=0)

        A = kernel(design, design, s) + lam * np.eye(len(design))
        B = kernel(design, grid_xy, s)
        cf = cho_factor(A, lower=True)
        v = cho_solve(cf, B)
        history[-1] = float(M - np.sum(B * v))
        if step == 0 or (step + 1) % 5 == 0:
            print(
                f"  greedy {step + 1:2d}: Σσ² = {history[-1]:8.2f} "
                f"(снижение {100 * (1 - history[-1] / history[0]):5.1f}%)",
                flush=True,
            )

    return np.array(chosen), np.array(history)


def snap_outside(pts: np.ndarray, candidates: np.ndarray, polygons) -> tuple[np.ndarray, int]:
    """Возвращает точки внутрь полигона: внешние — в ближайшего кандидата."""
    out = np.asarray(pts, dtype=float).copy()
    inside = points_in_polygons(out, polygons)
    idx = np.where(~inside)[0]
    for i in idx:
        d = np.linalg.norm(candidates - out[i], axis=1)
        out[i] = candidates[int(np.argmin(d))]
    return out, int(len(idx))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="сколько новых датчиков оптимизируем")
    ap.add_argument(
        "--domain",
        choices=["city", "rect"],
        default="city",
        help="city — полигон Ташкента (по умолчанию), rect — старый bbox + pad",
    )
    ap.add_argument("--grid", type=int, default=None, help="сетка N×N (по умолчанию 80 city / 60 rect)")
    ap.add_argument("--cand-step", type=int, default=2, help="прореживание кандидатов на сетке")
    ap.add_argument("--pad", type=float, default=None, help="отступ домена, км (0.3 city / 1.5 rect)")
    ap.add_argument("--refine-k", type=int, default=5, help="для скольких точек делать L-BFGS-B")
    ap.add_argument("--s", type=float, default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    field = json.loads((RES / "field_latest.json").read_text(encoding="utf-8"))
    tag = args.tag or field["tag"]
    s = float(args.s if args.s is not None else field["best"]["s_km"])
    lam = float(args.lam if args.lam is not None else field["best"]["lambda"])

    xy, y, lat, lon, origin, rows = load_snapshot(tag)
    origin_field = tuple(float(v) for v in field["origin_latlon"])
    if not np.allclose(origin, origin_field, atol=1e-12):
        raise SystemExit(f"Проекция не совпадает с field_latest: {origin} != {origin_field}")
    n = len(xy)

    domain = build_domain(
        xy,
        origin_field,
        kind=args.domain,
        grid_n=args.grid,
        cand_step=args.cand_step,
        pad_km=args.pad,
    )
    grid = domain["grid"]
    grid_full = domain["grid_full"]
    mask = domain["mask"]
    shape = domain["shape"]
    cand = domain["candidates"]
    xmin, xmax, ymin, ymax = domain["bounds"]
    polygons = domain["polygons_xy"]

    print(f"Снимок {tag}: n={n}, s={s:g} км, λ={lam:.3g}")
    print(
        f"Домен {args.domain}: сетка {domain['grid_n']}×{domain['grid_n']} "
        f"({len(grid)} точек внутри), кандидатов {len(cand)}, "
        f"отступ {domain['pad_km']:g} км"
    )

    # --- базовое поле дисперсии
    var0 = variance_field(xy, grid, s, lam)
    t0 = float(var0.sum())
    print(f"Σσ² до добавления: {t0:.2f}")

    # --- жадный выбор и кривая
    chosen_greedy, hist = greedy_fast(xy, cand, grid, s, lam, args.k)

    # --- уточнение координат L-BFGS-B (аналитический градиент)
    kref = min(args.refine_k, args.k)
    init = chosen_greedy[:kref]
    greedy_ref = float(total_variance(np.vstack([xy, init]), grid, s, lam))

    def fg(z):
        return total_variance_and_grad(xy, z.reshape(kref, 2), grid, s, lam)

    res = minimize(
        fg,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(xmin, xmax), (ymin, ymax)] * kref,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    refined = np.asarray(res.x, dtype=float).reshape(kref, 2)
    snapped = 0
    if polygons is not None:
        refined, snapped = snap_outside(refined, cand, polygons)
    t_ref = float(total_variance(np.vstack([xy, refined]), grid, s, lam))
    used_greedy = False
    if not np.isfinite(t_ref) or t_ref >= greedy_ref:
        refined = init.copy()
        t_ref = greedy_ref
        used_greedy = True
    inside_n = (
        int(points_in_polygons(refined, polygons).sum())
        if polygons is not None
        else kref
    )
    print(
        f"L-BFGS-B (k={kref}): Σσ² {greedy_ref:.2f} -> {t_ref:.2f} "
        f"(success={res.success}, nit={res.nit}, snapped={snapped}, "
        f"used_greedy={used_greedy}, inside={inside_n}/{kref})"
    )

    # --- графики
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = np.arange(len(hist))
    ax.plot(ks, hist, "o-", label="жадный выбор")
    ax.axhline(t0, color="gray", ls="--", lw=1, label="исходная сеть")
    ax.set_xlabel("число добавленных датчиков k")
    ax.set_ylabel("Σσ²(x) по городу")
    ax.set_title(f"Кривая «суммарная дисперсия — число датчиков» ({tag})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "placement_curve.png", dpi=130)
    plt.close(fig)

    def plot_design(pts: np.ndarray, title: str, fname: str, label: str):
        design = np.vstack([xy, pts])
        var_full = variance_field(design, grid_full, s, lam)
        var_plot = np.where(mask, var_full, np.nan).reshape(shape)
        gx = np.unique(grid_full[:, 0])
        gy = np.unique(grid_full[:, 1])
        gxx, gyy = np.meshgrid(gx, gy)
        fig, ax = plt.subplots(figsize=(8.5, 7))
        cf = ax.contourf(gxx, gyy, var_plot, levels=18, cmap="magma")
        fig.colorbar(cf, ax=ax, label="σ²(x) после добавления")
        if polygons is not None:
            for poly in polygons:
                for ring in poly:
                    ax.plot(
                        ring[:, 0],
                        ring[:, 1],
                        color="#38bdf8",
                        lw=1.2,
                        ls="--",
                        zorder=2,
                    )
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c="white",
            edgecolor="k",
            s=42,
            label="существующие",
            zorder=3,
        )
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c="#00e5ff",
            marker="*",
            s=220,
            edgecolor="k",
            label=label,
            zorder=4,
        )
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("x, км")
        ax.set_ylabel("y, км")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=130)
        plt.close(fig)

    plot_design(
        refined,
        f"Размещение {kref} новых датчиков (уточнённое), Σσ²={t_ref:.1f}",
        "placement_map.png",
        "новые (жадный+L-BFGS-B)",
    )
    if kref < args.k:
        plot_design(
            chosen_greedy[:kref],
            f"Жадное размещение {kref} датчиков до уточнения, Σσ²={greedy_ref:.1f}",
            "placement_map_greedy.png",
            "новые (жадный)",
        )

    # обратное преобразование км -> широта/долгота
    lat0, lon0 = origin_field
    lat_new = lat0 + refined[:, 1] / 110.574
    lon_new = lon0 + refined[:, 0] / (111.320 * np.cos(np.deg2rad(lat0)))

    nearest = []
    for i, p in enumerate(refined):
        d = np.linalg.norm(xy - p[None, :], axis=1)
        j = int(np.argmin(d))
        nearest.append(
            {
                "index": i + 1,
                "name": rows[j]["name"],
                "slug": rows[j]["slug"],
                "dist_km": round(float(d[j]), 2),
            }
        )

    res_obj = {
        "tag": tag,
        "s_km": s,
        "lambda": lam,
        "n_stations": int(n),
        "k_max": int(args.k),
        "domain": {
            "kind": args.domain,
            "grid_n": int(domain["grid_n"]),
            "cand_step": int(domain["cand_step"]),
            "pad_km": float(domain["pad_km"]),
            "inside_points": int(mask.sum()),
            "candidates": int(len(cand)),
            "osm_type": (domain["meta"] or {}).get("osm_type"),
            "osm_id": (domain["meta"] or {}).get("osm_id"),
            "name": (domain["meta"] or {}).get("display_name"),
        },
        "total_variance_initial": t0,
        "greedy_history": hist.tolist(),
        "greedy_chosen_xy": chosen_greedy.tolist(),
        "refine_k": int(kref),
        "refine_obj_before": float(greedy_ref),
        "refine_obj_after": float(t_ref),
        "refine_success": bool(res.success) and not used_greedy,
        "refine_nit": int(res.nit),
        "refine_snapped": int(snapped),
        "refine_used_greedy": bool(used_greedy),
        "refine_inside": int(inside_n),
        "refined_xy": refined.tolist(),
        "refined_latlon": np.column_stack([lat_new, lon_new]).tolist(),
        "refined_nearest": nearest,
        "candidates_xy": cand.tolist(),
        "origin_latlon": [float(lat0), float(lon0)],
    }
    (RES / f"placement_{tag}.json").write_text(
        json.dumps(res_obj, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (RES / "placement_latest.json").write_text(
        json.dumps(res_obj, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("Новые датчики (жадный, км):")
    for i, (px, py) in enumerate(chosen_greedy, 1):
        print(f"  {i:2d}: x={px:7.2f}, y={py:7.2f}")
    print("Новые датчики после L-BFGS-B (lat, lon):")
    for i, (la, lo) in enumerate(np.column_stack([lat_new, lon_new]), 1):
        print(f"  {i:2d}: {la:.5f}, {lo:.5f}")


if __name__ == "__main__":
    main()
