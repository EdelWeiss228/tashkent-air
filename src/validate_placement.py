#!/usr/bin/env python3
"""Валидация задачи размещения: скрываем существующие станции и смотрим,
куда жадный алгоритм поставил бы новые датчики.

Эксперименты:
1. Leave-one-out по всем 67 станциям: скрываем одну, k=1, измеряем расстояние
   от выбранной точки до скрытой. Сравниваем с равномерным случайным выбором
   кандидата и разделяем станции на «разреженные» и «плотные» по NN-расстоянию.
2. Групповое сокрытие 5 самых изолированных станций (k=5).
3. Групповое сокрытие 5 случайных станций (seed=0, k=5) — отрицательный контроль.

Запуск: .venv/bin/python src/validate_placement.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domain import build_domain  # noqa: E402
from rbf import kernel, project_km, total_variance  # noqa: E402
from run_placement import greedy_fast  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"


def load_snapshot(tag: str):
    rows = list(csv.DictReader((DATA / f"snapshot_{tag}.csv").open(encoding="utf-8")))
    lat = np.array([float(r["lat"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    y = np.array([float(r["pm25"]) for r in rows])
    x, yk, origin = project_km(lat, lon)
    return np.column_stack([x, yk]), y, rows, origin


def main() -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    field = json.loads((RES / "field_latest.json").read_text(encoding="utf-8"))
    tag = field["tag"]
    s = float(field["best"]["s_km"])
    lam = float(field["best"]["lambda"])
    xy, y, rows, origin = load_snapshot(tag)
    n = len(xy)
    names = [r["name"] for r in rows]
    slugs = [r["slug"] for r in rows]
    print(f"Валидация размещения: {tag}, n={n}, s={s:g}, λ={lam:.3g}")

    # домен и кандидаты — те же, что в run_placement.py (полигон города)
    domain = build_domain(xy, origin, kind="city")
    grid = domain["grid"]
    cand = domain["candidates"]
    polygons = domain["polygons_xy"]
    H = kernel(cand, grid, s)  # C × M — одинаков для всех фолдов
    print(f"Сетка {len(grid)}, кандидатов {len(cand)} (полигон Ташкента)")

    # NN-расстояния в полной сети
    dmat = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dmat, np.inf)
    nn = dmat.min(axis=1)
    nn_median = float(np.median(nn))

    # ---------------- 1. LOO по одной станции ----------------
    loo = []
    for i in range(n):
        mask = np.arange(n) != i
        D = xy[mask]
        A = kernel(D, D, s) + lam * np.eye(len(D))
        B = kernel(D, grid, s)
        cf = cho_factor(A, lower=True)
        Kdc = kernel(D, cand, s)
        Q = cho_solve(cf, Kdc)
        sden = 1.0 + lam - np.sum(Kdc * Q, axis=0)
        diff = H - Q.T @ B
        dec = np.sum(diff * diff, axis=1) / sden
        j = int(np.argmax(dec))
        chosen = cand[j]
        chosen_dist = float(np.linalg.norm(chosen - xy[i]))
        cand_dist = np.linalg.norm(cand - xy[i], axis=1)
        base_mean = float(cand_dist.mean())
        base_hit2 = float((cand_dist <= 2.0).mean())
        loo.append(
            {
                "slug": slugs[i],
                "name": names[i],
                "nn_km": float(nn[i]),
                "group": "sparse" if nn[i] >= nn_median else "dense",
                "hidden_xy": xy[i].tolist(),
                "chosen_xy": chosen.tolist(),
                "chosen_grid_index": j,
                "dist_to_hidden_km": chosen_dist,
                "baseline_mean_dist_km": base_mean,
                "hit2": bool(chosen_dist <= 2.0),
                "baseline_p_hit2": base_hit2,
                "delta_variance": float(dec[j]),
            }
        )

    d = np.array([r["dist_to_hidden_km"] for r in loo])
    base = np.array([r["baseline_mean_dist_km"] for r in loo])
    hit2 = np.array([r["hit2"] for r in loo])
    pbase = np.array([r["baseline_p_hit2"] for r in loo])
    is_sparse = np.array([r["group"] == "sparse" for r in loo])
    print("\nLOO-размещение (скрыли 1 станцию, алгоритм ставит 1 датчик):")
    print(
        f"  расстояние до скрытой: min={d.min():.2f} median={np.median(d):.2f} "
        f"mean={d.mean():.2f} p90={np.percentile(d, 90):.2f} max={d.max():.2f} км"
    )
    print(
        f"  случайный кандидат (baseline): mean={base.mean():.2f} median={np.median(base):.2f} км"
    )
    print(
        f"  попадание в 2 км: алгоритм {100 * hit2.mean():.1f}%, "
        f"случайный кандидат {100 * pbase.mean():.1f}%"
    )
    for grp, mask in (("разреженные (NN>=median)", is_sparse), ("плотные (NN<median)", ~is_sparse)):
        print(
            f"  {grp}: n={mask.sum()}, median dist={np.median(d[mask]):.2f} км, "
            f"hit2={100 * hit2[mask].mean():.1f}% (random {100 * pbase[mask].mean():.1f}%), "
            f"NN median={np.median(nn[mask]):.2f}"
        )
    # корреляция NN и расстояния восстановления
    corr = float(np.corrcoef(nn, d)[0, 1])
    print(f"  corr(NN, dist_recovery) = {corr:.2f}")

    # ---------------- 2, 3. Групповое сокрытие ----------------
    def group_experiment(hidden_idx, label):
        mask = np.ones(n, dtype=bool)
        mask[hidden_idx] = False
        design = xy[mask]
        hidden = xy[hidden_idx]
        k = len(hidden_idx)
        chosen, hist = greedy_fast(design, cand, grid, s, lam, k)
        # расстояния скрытая -> ближайшая выбранная
        dd = np.sqrt(((hidden[:, None, :] - chosen[None, :, :]) ** 2).sum(-1))
        hidden_dist = dd.min(axis=1)
        # baseline: 300 случайных наборов из k кандидатов без повторений
        rng = np.random.default_rng(12345)
        base_d = []
        for _ in range(300):
            sel = cand[rng.choice(len(cand), size=k, replace=False)]
            dm = np.sqrt(((hidden[:, None, :] - sel[None, :, :]) ** 2).sum(-1))
            base_d.append(dm.min(axis=1).mean())
        base_d = np.array(base_d)
        var_design_hidden = total_variance(np.vstack([design, hidden]), grid, s, lam)
        var_design_chosen = hist[-1]
        print(f"\nГрупповой тест «{label}»: скрыто {k}, Σσ²: hidden={var_design_hidden:.2f}, greedy={var_design_chosen:.2f}")
        print(
            f"  расстояние скрытая→ближайшая выбранная: {[round(float(x), 2) for x in hidden_dist]} "
            f"(median {np.median(hidden_dist):.2f} км)"
        )
        print(
            f"  random baseline mean dist: {base_d.mean():.2f} км "
            f"(95% интервал {np.percentile(base_d, 2.5):.2f}..{np.percentile(base_d, 97.5):.2f})"
        )
        return {
            "label": label,
            "hidden_indices": [int(i) for i in hidden_idx],
            "hidden_slugs": [slugs[i] for i in hidden_idx],
            "hidden_names": [names[i] for i in hidden_idx],
            "chosen_xy": chosen.tolist(),
            "greedy_history": hist.tolist(),
            "hidden_to_selected_km": hidden_dist.tolist(),
            "hidden_to_selected_median_km": float(np.median(hidden_dist)),
            "hidden_to_selected_mean_km": float(hidden_dist.mean()),
            "baseline_mean_km": float(base_d.mean()),
            "baseline_ci95": [float(np.percentile(base_d, 2.5)), float(np.percentile(base_d, 97.5))],
            "total_variance_hidden": float(var_design_hidden),
            "total_variance_greedy": float(var_design_chosen),
        }

    top5_iso = np.argsort(nn)[-5:][::-1]
    g_iso = group_experiment(top5_iso, "5 самых изолированных станций")
    rng = np.random.default_rng(0)
    rand5 = np.sort(rng.choice(n, size=5, replace=False))
    g_rand = group_experiment(rand5, "5 случайных станций (seed=0)")

    # ---------------- графики ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sc = axes[0].scatter(
        xy[:, 0],
        xy[:, 1],
        c=np.clip(d, 0, 4),
        cmap="viridis_r",
        s=55,
        edgecolor="k",
    )
    fig.colorbar(sc, ax=axes[0], label="расстояние до выбранной точки, км (обрезано на 4)")
    axes[0].set_title(f"LOO-валидация размещения (n={n}, s={s:g} км)")
    axes[0].set_xlabel("x, км")
    axes[0].set_ylabel("y, км")
    axes[0].set_aspect("equal")
    axes[0].grid(alpha=0.3)
    for poly in polygons:
        for ring in poly:
            axes[0].plot(ring[:, 0], ring[:, 1], color="#38bdf8", lw=1.0, ls="--")

    axes[1].scatter(nn, d, c=np.where(is_sparse, "#d62728", "#1f77b4"), alpha=0.8)
    lim = max(float(nn.max()), float(d.max())) * 1.05
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="y = x")
    axes[1].set_xlabel("расстояние до ближайшей существующей станции, км")
    axes[1].set_ylabel("расстояние до выбранной алгоритмом точки, км")
    axes[1].set_title("Восстановление скрытой станции: разреженные vs плотные")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "validation_loo_placement.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.scatter(xy[:, 0], xy[:, 1], c="lightgray", edgecolor="k", s=35, label="существующие (дизайн)")
    hid = xy[top5_iso]
    ax.scatter(hid[:, 0], hid[:, 1], c="#d62728", marker="v", s=160, edgecolor="k", label="скрытые (топ-5 изолированных)", zorder=4)
    ch = np.array(g_iso["chosen_xy"])
    ax.scatter(ch[:, 0], ch[:, 1], c="#00bcd4", marker="*", s=260, edgecolor="k", label="выбранные жадно (k=5)", zorder=5)
    for j in range(len(ch)):
        ax.annotate(str(j + 1), ch[j], textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x, км")
    ax.set_ylabel("y, км")
    for poly in polygons:
        for ring in poly:
            ax.plot(ring[:, 0], ring[:, 1], color="#38bdf8", lw=1.0, ls="--")
    ax.set_title("Групповая валидация: скрыты 5 самых изолированных станций")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "validation_group5.png", dpi=130)
    plt.close(fig)

    out = {
        "tag": tag,
        "n": n,
        "s_km": s,
        "lambda": lam,
        "domain": {
            "kind": "city",
            "grid_n": int(domain["grid_n"]),
            "inside_points": int(domain["mask"].sum()),
            "candidates": int(len(cand)),
        },
        "nn_median_km": nn_median,
        "loo": {
            "rows": loo,
            "summary": {
                "median_dist_km": float(np.median(d)),
                "mean_dist_km": float(d.mean()),
                "p90_dist_km": float(np.percentile(d, 90)),
                "hit2_rate": float(hit2.mean()),
                "baseline_mean_dist_km": float(base.mean()),
                "baseline_hit2_rate": float(pbase.mean()),
                "corr_nn_dist": corr,
                "sparse_n": int(is_sparse.sum()),
                "sparse_median_dist_km": float(np.median(d[is_sparse])),
                "dense_n": int((~is_sparse).sum()),
                "dense_median_dist_km": float(np.median(d[~is_sparse])),
                "sparse_hit2_rate": float(hit2[is_sparse].mean()),
                "dense_hit2_rate": float(hit2[~is_sparse].mean()),
            },
        },
        "group_isolated5": g_iso,
        "group_random5_seed0": g_rand,
    }
    (RES / "placement_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\nСохранено: results/placement_validation.json, figures/validation_*.png")


if __name__ == "__main__":
    main()
