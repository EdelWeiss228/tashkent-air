#!/usr/bin/env python3
"""H3: сравнение референсных станций Uzhydromet с ближайшими low-cost.

Для каждой из 4 референсных станций ищем ближайшие low-cost станции, считаем
общие дневные наблюдения (16.11–16.12.2026): корреляцию, средние, смещение,
RMSE и линейную регрессию. Отдельно проверяем почти со-локализованную пару
Tashselmash — Botkin street (108 м).

Запуск: .venv/bin/python src/analyze_reference.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"


def read_csv(name: str) -> list[dict]:
    return list(csv.DictReader((DATA / name).open(encoding="utf-8")))


def dist_km(a, b):
    lat = math.radians((a[0] + b[0]) / 2)
    return 111.32 * math.hypot((a[1] - b[1]) * math.cos(lat), a[0] - b[0])


def metrics(ref_dates: dict[str, float], low_dates: dict[str, float]):
    common = sorted(set(ref_dates) & set(low_dates))
    if len(common) < 5:
        return None
    r = np.array([ref_dates[d] for d in common])
    l = np.array([low_dates[d] for d in common])
    slope, intercept = np.polyfit(r, l, 1)
    return {
        "n_days": len(common),
        "corr": float(np.corrcoef(r, l)[0, 1]),
        "ref_mean": float(r.mean()),
        "low_mean": float(l.mean()),
        "bias_low_minus_ref": float((l - r).mean()),
        "rmse": float(np.sqrt(np.mean((l - r) ** 2))),
        "slope_low_vs_ref": float(slope),
        "intercept": float(intercept),
        "ratio_means": float(l.mean() / r.mean()) if r.mean() else None,
    }


def main() -> None:
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    stations = read_csv("stations.csv")
    refs = [r for r in stations if r["has_low_cost_sensor"] == "False"]
    lows = [r for r in stations if r["has_low_cost_sensor"] == "True"]
    daily = read_csv("daily.csv")
    series = defaultdict(dict)
    for r in daily:
        if r["pm25"] != "":
            series[r["slug"]][r["ts"][:10]] = float(r["pm25"])

    print(f"Референсных станций: {len(refs)}, low-cost: {len(lows)}")
    out = {"references": [], "colocated_pairs": []}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    axes = axes.ravel()
    dates_grid = sorted({d for s in series.values() for d in s})

    for ax, ref in zip(axes, refs):
        rcoord = (float(ref["lat"]), float(ref["lon"]))
        neigh = []
        for low in lows:
            d = dist_km(rcoord, (float(low["lat"]), float(low["lon"])))
            if d <= 5.0:
                m = metrics(series[ref["slug"]], series[low["slug"]])
                if m is not None:
                    neigh.append(
                        {
                            "slug": low["slug"],
                            "name": low["name"],
                            "dist_km": float(d),
                            **m,
                        }
                    )
        neigh.sort(key=lambda x: x["dist_km"])
        out["references"].append(
            {
                "slug": ref["slug"],
                "name": ref["name"],
                "lat": float(ref["lat"]),
                "lon": float(ref["lon"]),
                "n_days": len(series[ref["slug"]]),
                "nearby_low_cost": neigh,
            }
        )
        print(f"\n{ref['name']} ({ref['slug']}), дней: {len(series[ref['slug']])}")
        for n in neigh[:4]:
            print(
                f"  {n['name'][:36]:36s} {n['dist_km']:5.2f} км  n={n['n_days']:2d}  "
                f"r={n['corr']:.3f}  ref={n['ref_mean']:.1f} low={n['low_mean']:.1f}  "
                f"bias={n['bias_low_minus_ref']:+.1f}  RMSE={n['rmse']:.1f}"
            )
        ax.plot(
            dates_grid,
            [series[ref["slug"]].get(d, np.nan) for d in dates_grid],
            "k-",
            lw=2,
            label=f"Uzhydromet: {ref['name']}",
        )
        if neigh:
            n0 = neigh[0]
            ax.plot(
                dates_grid,
                [series[n0["slug"]].get(d, np.nan) for d in dates_grid],
                "o-",
                ms=3,
                lw=1.2,
                color="#1f77b4",
                label=f"low-cost: {n0['name'][:28]} ({n0['dist_km']:.2f} км, r={n0['corr']:.2f})",
            )
        ax.set_title(ref["name"])
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.legend(fontsize=7)
        ax.set_ylabel("PM2.5, мкг/м³")
        if neigh:
            out["colocated_pairs"].append(
                {"ref_slug": ref["slug"], "nearest": n0}
            )

    fig.suptitle("Референсные Uzhydromet vs ближайшие low-cost (дневные значения, ноябрь–декабрь 2026)")
    fig.tight_layout()
    fig.savefig(FIG / "reference_vs_lowcost.png", dpi=130)
    plt.close(fig)

    (RES / "reference_comparison.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("\nСохранено: results/reference_comparison.json, figures/reference_vs_lowcost.png")


if __name__ == "__main__":
    main()
