#!/usr/bin/env python3
"""Аудит данных IQAir: полнота, диапазоны, согласованность агрегатов и покрытие.

Читает только data/processed/*.csv (результат src/fetch_iqair.py) и сохраняет
машиночитаемый отчёт results/data_audit.json. Ничего не меняет.

Запуск: .venv/bin/python src/audit_data.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"

CITY_CENTER = (41.26465, 69.21627)  # центр Ташкента (широта, долгота)
EXPECTED_MONTHS_2_12 = [f"2026-{m:02d}" for m in range(2, 13)]
PRIMARY_START, PRIMARY_END = "2026-12-09", "2026-12-15"


def read_csv(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pm25_values(rows: list[dict]) -> list[float]:
    return [float(r["pm25"]) for r in rows if r.get("pm25") not in (None, "")]


def summary_stats(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(a.size),
        "min": float(a.min()) if a.size else None,
        "mean": float(a.mean()) if a.size else None,
        "median": float(np.median(a)) if a.size else None,
        "max": float(a.max()) if a.size else None,
        "zeros": int((a == 0).sum()),
        "negatives": int((a < 0).sum()),
    }


def project_xy(lat: np.ndarray, lon: np.ndarray):
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    x = (lon - lon0) * 111.320 * math.cos(math.radians(lat0))
    y = (lat - lat0) * 110.574
    return np.column_stack([x, y]), (lat0, lon0)


def spatial_stats(stations: list[dict], label: str) -> dict:
    lat = np.array([float(s["lat"]) for s in stations])
    lon = np.array([float(s["lon"]) for s in stations])
    xy, origin = project_xy(lat, lon)
    dmat = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1))
    np.fill_diagonal(dmat, np.inf)
    nn = dmat.min(axis=1)
    clat, clon = CITY_CENTER
    quad = {
        "NE": int(((lat >= clat) & (lon >= clon)).sum()),
        "NW": int(((lat >= clat) & (lon < clon)).sum()),
        "SE": int(((lat < clat) & (lon >= clon)).sum()),
        "SW": int(((lat < clat) & (lon < clon)).sum()),
    }
    try:
        hull = ConvexHull(xy)
        hull_area = float(hull.volume)  # для 2D ConvexHull.volume — площадь
    except Exception:  # pragma: no cover
        hull_area = None
    return {
        "label": label,
        "n": len(stations),
        "lat_range": [float(lat.min()), float(lat.max())],
        "lon_range": [float(lon.min()), float(lon.max())],
        "quadrants_rel_city_center": quad,
        "center_used": list(CITY_CENTER),
        "west_of_69.20": int((lon < 69.20).sum()),
        "south_of_41.25": int((lat < 41.25).sum()),
        "north_of_41.32": int((lat > 41.32).sum()),
        "east_of_69.35": int((lon > 69.35).sum()),
        "nn_median_km": float(np.median(nn)),
        "nn_p90_km": float(np.percentile(nn, 90)),
        "nn_max_km": float(nn.max()),
        "nn_max_station": stations[int(np.argmax(nn))]["slug"],
        "hull_area_km2": hull_area,
        "projection_origin": list(origin),
    }


def main() -> None:
    RES.mkdir(exist_ok=True)
    stations = read_csv("stations.csv")
    hourly = read_csv("hourly.csv")
    daily = read_csv("daily.csv")
    monthly = read_csv("monthly.csv")

    st_by_slug = {s["slug"]: s for s in stations}
    out: dict = {}

    # ---------------- 1. Станции
    broken_contrib = [
        s["slug"]
        for s in stations
        if any(ch in s.get("contributors", "") for ch in ("Ð", "Ñ", "\x9d"))
    ]
    no_coords = [s["slug"] for s in stations if not s.get("lat") or not s.get("lon")]
    out["stations"] = {
        "n": len(stations),
        "low_cost": sum(s["has_low_cost_sensor"] == "True" for s in stations),
        "reference_uzhydromet": sum(s["has_low_cost_sensor"] == "False" for s in stations),
        "is_daily_average_true": sum(s["is_daily_average"] == "True" for s in stations),
        "is_active_true": sum(s["is_active"] == "True" for s in stations),
        "no_coords": no_coords,
        "broken_contributors": broken_contrib,
        "reference_slugs": [
            s["slug"] for s in stations if s["has_low_cost_sensor"] == "False"
        ],
    }

    # группы одинаковых координат (5 знаков)
    groups: dict[tuple[float, float], list[str]] = defaultdict(list)
    for s in stations:
        groups[(round(float(s["lat"]), 5), round(float(s["lon"]), 5))].append(s["slug"])
    out["stations"]["duplicate_coordinate_groups"] = [
        {"lat": lat, "lon": lon, "slugs": slugs}
        for (lat, lon), slugs in sorted(groups.items())
        if len(slugs) > 1
    ]

    # ---------------- 2. Значения и покрытие по таблицам
    table_stats = {}
    for name, rows in (("hourly", hourly), ("daily", daily), ("monthly", monthly)):
        vals = pm25_values(rows)
        stamps = sorted(r["ts"] for r in rows if r.get("ts"))
        by_slug = Counter(r["slug"] for r in rows if r.get("pm25") not in (None, ""))
        counts = np.array(list(by_slug.values()), dtype=int)
        table_stats[name] = {
            "rows_total": len(rows),
            "rows_pm25": len(vals),
            "stations_with_pm25": len(by_slug),
            "ts_min": stamps[0] if stamps else None,
            "ts_max": stamps[-1] if stamps else None,
            "pm25": summary_stats(vals),
            "per_station_counts": {
                "min": int(counts.min()) if len(counts) else None,
                "median": float(np.median(counts)) if len(counts) else None,
                "max": int(counts.max()) if len(counts) else None,
            },
            "other_pollutants_nonempty": {
                col: int(sum(r.get(col) not in (None, "") for r in rows))
                for col in ("pm10", "o3", "no2", "so2")
            },
        }
    out["tables"] = table_stats

    # ---------------- 3. Месяцы и сезонность
    monthly_by_month: dict[str, dict[str, float]] = defaultdict(dict)
    for r in monthly:
        if r.get("pm25") not in (None, ""):
            monthly_by_month[r["ts"][:7]][r["slug"]] = float(r["pm25"])
    month_summary = {}
    for m in sorted(monthly_by_month):
        vals = list(monthly_by_month[m].values())
        month_summary[m] = {
            "n_stations": len(vals),
            "median": float(np.median(vals)),
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    station_months: dict[str, set[str]] = defaultdict(set)
    for m, d in monthly_by_month.items():
        for slug in d:
            station_months[slug].add(m)
    full_11 = [s for s, ms in station_months.items() if all(m in ms for m in EXPECTED_MONTHS_2_12)]
    out["monthly"] = {
        "months": month_summary,
        "january_2026_nonempty": len(monthly_by_month.get("2026-01", {})),
        "stations_with_all_feb_dec": len(full_11),
        "december_stations": len(monthly_by_month.get("2026-12", {})),
    }

    # ---------------- 4. Дневное покрытие
    daily_by_station: dict[str, dict[str, float]] = defaultdict(dict)
    daily_by_date: dict[str, int] = Counter()
    for r in daily:
        if r.get("pm25") not in (None, ""):
            day = r["ts"][:10]
            daily_by_station[r["slug"]][day] = float(r["pm25"])
            daily_by_date[day] += 1
    counts_daily = {s: len(d) for s, d in daily_by_station.items()}
    low_cov = sorted(
        [(s, c) for s, c in counts_daily.items() if c < 29], key=lambda x: x[1]
    )
    primary_counts = {
        s: sum(1 for day in d if PRIMARY_START <= day <= PRIMARY_END)
        for s, d in daily_by_station.items()
    }
    out["daily"] = {
        "n_dates": len(daily_by_date),
        "dates_min": min(daily_by_date),
        "dates_max": max(daily_by_date),
        "stations_ge_29_days": sum(c >= 29 for c in counts_daily.values()),
        "stations_lt_29_days": [
            {"slug": s, "n_days": c, "name": st_by_slug.get(s, {}).get("name", "")}
            for s, c in low_cov
        ],
        "primary_window": {
            "start": PRIMARY_START,
            "end": PRIMARY_END,
            "stations_ge_4_days": sum(c >= 4 for c in primary_counts.values()),
            "stations_7_days": sum(c == 7 for c in primary_counts.values()),
            "stations_lt_4_days": sorted(
                [(s, c) for s, c in primary_counts.items() if c < 4]
            ),
            "by_date": {
                day: daily_by_date[day]
                for day in sorted(daily_by_date)
                if PRIMARY_START <= day <= PRIMARY_END
            },
        },
    }

    # ---------------- 5. Согласованность агрегатов
    # 5.1 monthly(Dec) vs mean(daily 1..16 Dec)
    dec_month = monthly_by_month.get("2026-12", {})
    diffs = []
    for slug, mval in dec_month.items():
        xs = [
            v for day, v in daily_by_station.get(slug, {}).items() if day.startswith("2026-12")
        ]
        if xs:
            diffs.append(float(np.mean(xs)) - mval)
    diffs_a = np.asarray(diffs, dtype=float)
    out["consistency_daily_monthly_dec"] = {
        "n": int(diffs_a.size),
        "median_abs_diff": float(np.median(np.abs(diffs_a))),
        "max_abs_diff": float(np.max(np.abs(diffs_a))),
        "mean_diff": float(diffs_a.mean()),
    }

    # 5.2 hourly mean полного дня vs daily (дни с >=20 часовыми значениями)
    hourly_by_day: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in hourly:
        if r.get("pm25") not in (None, ""):
            hourly_by_day[r["slug"]][r["ts"][:10]].append(float(r["pm25"]))
    hd_diffs = []
    hd_by_day = {}
    for day in sorted({d for dd in hourly_by_day.values() for d in dd}):
        day_diffs = []
        for slug, dd in hourly_by_day.items():
            if day in dd and len(dd[day]) >= 20:
                dval = daily_by_station.get(slug, {}).get(day)
                if dval is not None:
                    day_diffs.append(float(np.mean(dd[day])) - dval)
        if day_diffs:
            hd_by_day[day] = {
                "n": len(day_diffs),
                "mean_diff": float(np.mean(day_diffs)),
                "max_abs_diff": float(np.max(np.abs(day_diffs))),
            }
            hd_diffs.extend(day_diffs)
    out["consistency_hourly_daily"] = {
        "by_day": hd_by_day,
        "overall_n": len(hd_diffs),
        "overall_max_abs_diff": float(np.max(np.abs(hd_diffs))) if hd_diffs else None,
    }

    # 5.3 корреляция дневных рядов между станциями (>=29 дней)
    good = [s for s, d in daily_by_station.items() if len(d) >= 29]
    all_days = sorted({day for s in good for day in daily_by_station[s]})
    mat = np.full((len(good), len(all_days)), np.nan)
    day_idx = {day: j for j, day in enumerate(all_days)}
    for i, s in enumerate(good):
        for day, v in daily_by_station[s].items():
            mat[i, day_idx[day]] = v
    cors = []
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            m = np.isfinite(mat[i]) & np.isfinite(mat[j])
            if m.sum() >= 10:
                cors.append(float(np.corrcoef(mat[i, m], mat[j, m])[0, 1]))
    c = np.asarray(cors)
    out["consistency_interstation_daily"] = {
        "n_stations": len(good),
        "pairs": int(c.size),
        "corr_median": float(np.median(c)),
        "corr_min": float(c.min()),
        "corr_p5": float(np.percentile(c, 5)),
        "corr_max": float(c.max()),
    }

    # ---------------- 6. Пространственное покрытие
    sp_all = spatial_stats(stations, "all_71")
    # сеть после чистки: без country-house, дубль 110-school объединён (69 точек)
    cleaned = [
        s
        for s in stations
        if s["slug"] != "country-house" and s["slug"] != "110-school_2"
    ]
    sp_clean = spatial_stats(cleaned, "network_cleaned_69")
    # расстояния от country-house до сети
    ch = st_by_slug.get("country-house")
    if ch is not None:
        clean_xy, _ = project_xy(
            np.array([float(s["lat"]) for s in cleaned]),
            np.array([float(s["lon"]) for s in cleaned]),
        )
        ch_lat, ch_lon = float(ch["lat"]), float(ch["lon"])
        lat0, lon0 = (
            float(np.mean([float(s["lat"]) for s in cleaned])),
            float(np.mean([float(s["lon"]) for s in cleaned])),
        )
        ch_xy = np.array(
            [
                (ch_lon - lon0) * 111.320 * math.cos(math.radians(lat0)),
                (ch_lat - lat0) * 110.574,
            ]
        )
        d = np.sqrt(((clean_xy - ch_xy) ** 2).sum(axis=1))
        sp_clean["country_house_nearest_km"] = float(d.min())
        sp_clean["country_house_nearest_slug"] = cleaned[int(np.argmin(d))]["slug"]

    snapshot_path = DATA / "snapshot_daily_2026-12-09_2026-12-15.csv"
    sp_snapshot = spatial_stats(
        read_csv(snapshot_path.name), "snapshot_67"
    ) if snapshot_path.exists() else None
    out["spatial"] = {"all": sp_all, "cleaned": sp_clean, "snapshot": sp_snapshot}

    (RES / "data_audit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # ---------------- печать
    print(f"Станций: {out['stations']['n']} (low-cost {out['stations']['low_cost']}, "
          f"референсных {out['stations']['reference_uzhydromet']})")
    print(f"Битых имён контрибьюторов: {len(broken_contrib)}; без координат: {len(no_coords)}")
    print(f"Группы дублей координат: {out['stations']['duplicate_coordinate_groups']}")
    print("\nТаблицы:")
    for name, st in table_stats.items():
        p = st["pm25"]
        print(
            f"  {name:8s}: строк {st['rows_total']}, pm25 {st['rows_pm25']}, "
            f"станций {st['stations_with_pm25']}, диапазон {p['min']:.1f}–{p['max']:.1f}, "
            f"медиана {p['median']:.1f}, min/max строк на станцию "
            f"{st['per_station_counts']['min']}/{st['per_station_counts']['max']}"
        )
    print("\nМесячная медиана по станциям (мкг/м³):")
    print("  " + ", ".join(f"{m[-2:]}:{v['median']:.1f}" for m, v in month_summary.items()))
    print(f"  Январь пуст: {out['monthly']['january_2026_nonempty']} станций; "
          f"все 11 месяцев (фев–дек): {out['monthly']['stations_with_all_feb_dec']}")
    dw = out["daily"]
    print(f"\nДни: {dw['dates_min']}..{dw['dates_max']} ({dw['n_dates']} дней); "
          f"станций >=29 дней: {dw['stations_ge_29_days']}, <29: {len(dw['stations_lt_29_days'])}")
    pw = dw["primary_window"]
    print(f"Окно {pw['start']}..{pw['end']}: станций >=4 дней {pw['stations_ge_4_days']}, "
          f"ровно 7 дней {pw['stations_7_days']}, <4 дней {len(pw['stations_lt_4_days'])}")
    print(f"  по датам: {pw['by_date']}")
    cm = out["consistency_daily_monthly_dec"]
    print(f"\nСогласованность monthly Dec vs daily Dec 1–16: n={cm['n']}, "
          f"медиана |Δ|={cm['median_abs_diff']:.2f}, max |Δ|={cm['max_abs_diff']:.2f}")
    hd = out["consistency_hourly_daily"]
    print(f"Согласованность hourly mean vs daily: n={hd['overall_n']}, "
          f"max |Δ|={hd['overall_max_abs_diff']:.3f}; по дням {hd['by_day']}")
    cc = out["consistency_interstation_daily"]
    print(f"Корреляция дневных рядов ({cc['n_stations']} станций, {cc['pairs']} пар): "
          f"медиана {cc['corr_median']:.2f}, диапазон {cc['corr_min']:.2f}..{cc['corr_max']:.2f}")
    for sp in (sp_all, sp_clean, sp_snapshot):
        if sp is None:
            continue
        q = sp["quadrants_rel_city_center"]
        print(f"\nПокрытие [{sp['label']}] n={sp['n']}: NE {q['NE']}, NW {q['NW']}, "
              f"SE {q['SE']}, SW {q['SW']}; NN median {sp['nn_median_km']:.2f} км, "
              f"p90 {sp['nn_p90_km']:.2f}, max {sp['nn_max_km']:.2f}; "
              f"выпуклая оболочка {sp['hull_area_km2']:.1f} км²")
        print(f"  запад<69.20: {sp['west_of_69.20']}, юг<41.25: {sp['south_of_41.25']}, "
              f"север>41.32: {sp['north_of_41.32']}, восток>69.35: {sp['east_of_69.35']}")
    print(f"  Country House: до сети {sp_clean.get('country_house_nearest_km', float('nan')):.2f} км")
    print(f"  В окне <4 дней: {pw['stations_lt_4_days']}")
    print("\nСохранено: results/data_audit.json")


if __name__ == "__main__":
    main()
