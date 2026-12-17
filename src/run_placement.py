#!/usr/bin/env python3
"""Задача 2: оптимальное размещение k новых датчиков.

Жадный алгоритм по суммарной дисперсии σ²(x) на сетке + уточнение координат
L-BFGS-B. Используется быстрая формула прироста (rank-one update):

  при добавлении точки c в дизайн D (A = K_DD + λI, B = K_DG, h_c = k(c, G))
  уменьшение суммарной дисперсии равно
      || h_c - (A^{-1} b_c)^T B ||² / (1 + λ - b_c^T A^{-1} b_c),
  где b_c = k(D, c).

Запуск:
  python src/run_placement.py --k 10 --grid 60 --cand-step 2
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
from rbf import (  # noqa: E402
    kernel,
    project_km,
    total_variance,
    variance_field,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"


def load_snapshot(tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = DATA / f"snapshot_{tag}.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    y = np.array([float(r["pm25"]) for r in rows])
    x, yk, origin = project_km(lat, lon)
    return np.column_stack([x, yk]), y, lat, lon


def greedy_fast(
    stations_xy: np.ndarray,
    candidates_xy: np.ndarray,
    grid_xy: np.ndarray,
    s: float,
    lam: float,
    k_max: int,
):
    """Точный жадный выбор по total variance с быстрым пересчётом."""
    design = stations_xy.copy()
    avail = candidates_xy.copy()
    M = len(grid_xy)
    chosen = []

    A = kernel(design, design, s) + lam * np.eye(len(design))
    B = kernel(design, grid_xy, s)  # n × M
    # начальная суммарная дисперсия
    cf = cho_factor(A, lower=True)
    v0 = cho_solve(cf, B)  # n × M
    base_var = float(M - np.sum(B * v0))
    history = [base_var]

    for step in range(k_max):
        if len(avail) == 0:
            break
        # K_Dcand (n × C), H = K_cand,G (C × M)
        Kdc = kernel(design, avail, s)
        H = kernel(avail, grid_xy, s)
        Q = cho_solve(cf, Kdc)  # n × C
        sden = 1.0 + lam - np.sum(Kdc * Q, axis=0)  # C
        # предсказание старым дизайном в точках сетки: Q^T B (C × M)
        diff = H - Q.T @ B
        dec = np.sum(diff * diff, axis=1) / sden
        # страховка от численного шума
        best = int(np.argmax(dec))
        chosen.append(avail[best].copy())
        history.append(history[-1] - float(dec[best]))
        design = np.vstack([design, avail[best]])
        avail = np.delete(avail, best, axis=0)

        A = kernel(design, design, s) + lam * np.eye(len(design))
        B = kernel(design, grid_xy, s)
        cf = cho_factor(A, lower=True)
        # пересчёт точного значения, чтобы не копить ошибку
        v = cho_solve(cf, B)
        history[-1] = float(M - np.sum(B * v))
        if step == 0 or (step + 1) % 5 == 0:
            print(
                f"  greedy {step + 1:2d}: Σσ² = {history[-1]:8.2f} "
                f"(снижение {100 * (1 - history[-1] / history[0]):5.1f}%)",
                flush=True,
            )

    return np.array(chosen), np.array(history)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="сколько новых датчиков оптимизируем")
    ap.add_argument("--grid", type=int, default=60, help="сетка N×N для жадного шага")
    ap.add_argument("--cand-step", type=int, default=2, help="прореживание кандидатов на сетке")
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

    xy, y, lat, lon = load_snapshot(tag)
    n = len(xy)
    print(f"Снимок {tag}: n={n}, s={s:g} км, λ={lam:.3g}")

    pad = 1.5
    xmin, xmax = xy[:, 0].min() - pad, xy[:, 0].max() + pad
    ymin, ymax = xy[:, 1].min() - pad, xy[:, 1].max() + pad
    gx = np.linspace(xmin, xmax, args.grid)
    gy = np.linspace(ymin, ymax, args.grid)
    GX, GY = np.meshgrid(gx, gy)
    grid = np.column_stack([GX.ravel(), GY.ravel()])
    cand = grid.reshape(args.grid, args.grid, 2)[:: args.cand_step, :: args.cand_step].reshape(-1, 2)
    print(f"Сетка {args.grid}×{args.grid} = {len(grid)}, кандидатов {len(cand)}, k={args.k}")

    # --- базовое поле дисперсии
    var0 = variance_field(xy, grid, s, lam)
    t0 = float(var0.sum())
    print(f"Σσ² до добавления: {t0:.2f}")

    # --- жадный выбор и кривая
    chosen_greedy, hist = greedy_fast(xy, cand, grid, s, lam, args.k)

    # --- уточнение координат L-BFGS-B
    kref = min(args.refine_k, args.k)
    init = chosen_greedy[:kref]
    bounds = ((xmin, xmax), (ymin, ymax))

    def obj(z):
        pts = z.reshape(kref, 2)
        design = np.vstack([xy, pts])
        return total_variance(design, grid, s, lam)

    x0 = init.ravel()
    res = minimize(
        obj,
        x0,
        method="L-BFGS-B",
        bounds=[bounds[0], bounds[1]] * kref,
        options={"maxiter": 300, "ftol": 1e-10},
    )
    refined = res.x.reshape(kref, 2)
    t_ref = float(obj(res.x))
    t_greedy_ref = float(obj(init.ravel()))
    print(
        f"L-BFGS-B (k={kref}): Σσ² {t_greedy_ref:.2f} -> {t_ref:.2f} "
        f"(success={res.success}, nit={res.nit}, msg={res.message})"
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

    def plot_design(pts: np.ndarray, title: str, fname: str):
        design = np.vstack([xy, pts])
        var = variance_field(design, grid, s, lam).reshape(GX.shape)
        fig, ax = plt.subplots(figsize=(8.5, 7))
        cf = ax.contourf(GX, GY, var, levels=18, cmap="magma")
        fig.colorbar(cf, ax=ax, label="σ²(x) после добавления")
        ax.scatter(xy[:, 0], xy[:, 1], c="white", edgecolor="k", s=42, label="существующие", zorder=3)
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            c="#00e5ff",
            marker="*",
            s=220,
            edgecolor="k",
            label="новые (жадный+L-BFGS-B)",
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

    plot_design(refined, f"Размещение {kref} новых датчиков (уточнённое), Σσ²={t_ref:.1f}", "placement_map.png")
    if kref < args.k:
        plot_design(
            chosen_greedy[:kref],
            f"Жадное размещение {kref} датчиков до уточнения, Σσ²={t_greedy_ref:.1f}",
            "placement_map_greedy.png",
        )

    # обратное преобразование км -> широта/долгота
    origin_lat, origin_lon = field["origin_latlon"]
    lat0, lon0 = float(origin_lat), float(origin_lon)
    # В project_km lat0/lon0 — средние по снимку; координаты x,y считаны от них.
    lat_new = lat0 + refined[:, 1] / 110.574
    lon_new = lon0 + refined[:, 0] / (111.320 * np.cos(np.deg2rad(lat0)))

    res_obj = {
        "tag": tag,
        "s_km": s,
        "lambda": lam,
        "n_stations": int(n),
        "k_max": int(args.k),
        "grid": int(args.grid),
        "cand_step": int(args.cand_step),
        "total_variance_initial": t0,
        "greedy_history": hist.tolist(),
        "greedy_chosen_xy": chosen_greedy.tolist(),
        "refine_k": int(kref),
        "refine_obj_before": t_greedy_ref,
        "refine_obj_after": t_ref,
        "refine_success": bool(res.success),
        "refine_nit": int(res.nit),
        "refined_xy": refined.tolist(),
        "refined_latlon": np.column_stack([lat_new, lon_new]).tolist(),
        "candidates_xy": cand.tolist(),
        "origin_latlon": [lat0, lon0],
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
