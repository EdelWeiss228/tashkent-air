#!/usr/bin/env python3
"""Сбор ретроспективы PM2.5 по станциям IQAir в Ташкенте.

1. Берёт список станций из сохранённой страницы карты `data/raw/iqair/map.html`.
2. Для каждой станции скачивает `.data`-ответ через reader r.jina.ai (сам IQAir
   закрыт Vercel-челленджем), декодирует turbo-stream и сохраняет:
     data/raw/iqair/raw/<slug>.data.gz   — сырой ответ
     data/raw/iqair/stations/<slug>.json — разобранные детали + измерения
3. Собирает `data/processed/{stations,hourly,daily,monthly}.csv` и печатает покрытие.

Запуск:  python3 src/fetch_iqair.py [--delay 2.0] [--force]
Повторный запуск докачивает только то, чего нет (resume).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iqair_stream import parse_station_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "iqair"
RAW_PAGES = RAW_DIR / "raw"
STATIONS_DIR = RAW_DIR / "stations"
PROCESSED = ROOT / "data" / "processed"
MAP_HTML = RAW_DIR / "map.html"

CITY_PATH = "uzbekistan/toshkent-shahri/tashkent"
SITE = "https://www.iqair.com"
READER = "https://r.jina.ai/"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)


def station_links() -> list[tuple[str, str]]:
    html = MAP_HTML.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(rf'href="(/air-quality/{re.escape(CITY_PATH)}/[^"#?]+)"')
    slugs: list[str] = []
    for m in pat.finditer(html):
        slug = m.group(1).rstrip("/").rsplit("/", 1)[-1]
        if slug and slug not in slugs:
            slugs.append(slug)
    return [(s, f"{SITE}/air-quality/{CITY_PATH}/{s}") for s in slugs]


def http_get(url: str, fmt: str, timeout: int = 120) -> str:
    req = urllib.request.Request(
        READER + url,
        headers={
            "x-return-format": fmt,
            "User-Agent": UA,
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def looks_like_stream(text: str) -> bool:
    return text.lstrip().startswith("[") and "Vercel Security Checkpoint" not in text


def fetch_station(slug: str, url: str, delay: float, retries: int) -> None:
    raw_gz = RAW_PAGES / f"{slug}.data.gz"
    out_json = STATIONS_DIR / f"{slug}.json"
    if out_json.exists() and raw_gz.exists():
        return
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            text = http_get(url + ".data", "text")
            if not looks_like_stream(text):
                raise ValueError("reader вернул не поток (Vercel checkpoint?)")
            decoded = parse_station_data(text)
            raw_gz.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(raw_gz, "wt", encoding="utf-8") as f:
                f.write(text)
            record = {
                "slug": slug,
                "url": url,
                "source": "iqair.com station page (.data via r.jina.ai)",
                "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **decoded,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < retries:
                wait = delay + 6 * attempt + random.uniform(0, 3)
                time.sleep(wait)
    raise RuntimeError(f"{slug}: не удалось скачать: {last_err}")


def fix_mojibake(s):
    """Чинит имена вроде «ÐœÐ°Ð´Ð¸Ð½Ð°» (UTF-8, прочитанный как cp1252/latin-1).

    В одной строке могут смешиваться символы cp1252 (€, œ, …) и C1-контролы
    (U+0080–U+009F), поэтому кодируем каждый символ в байт отдельно.
    """
    if not isinstance(s, str) or not s:
        return s
    if any(ch in s for ch in "ÐÑÃÂ"):
        try:
            bs = bytearray()
            for ch in s:
                try:
                    bs.extend(ch.encode("latin-1"))
                except UnicodeEncodeError:
                    bs.extend(ch.encode("cp1252"))
            return bytes(bs).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return s


def flatten_measurement(slug: str, item: dict) -> dict:
    def pol(name: str, field: str = "concentration"):
        v = item.get(name)
        return v.get(field) if isinstance(v, dict) else None

    return {
        "slug": slug,
        "ts": item.get("ts"),
        "aqi": item.get("aqi"),
        "pm25": pol("pm25"),
        "pm25_aqi": pol("pm25", "aqi"),
        "pm10": pol("pm10"),
        "o3": pol("o3"),
        "no2": pol("no2"),
        "so2": pol("so2"),
    }


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def build_processed() -> None:
    stations_rows: list[dict] = []
    hourly_rows: list[dict] = []
    daily_rows: list[dict] = []
    monthly_rows: list[dict] = []
    records = []
    for p in sorted(STATIONS_DIR.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        records.append(rec)
        d = rec["details"]
        coords = d.get("coordinates") or {}
        cur = d.get("current") or {}
        contributors = d.get("contributors") or []
        stations_rows.append(
            {
                "slug": rec["slug"],
                "station_id": d.get("id"),
                "name": fix_mojibake(d.get("name")),
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "city": fix_mojibake(d.get("city")),
                "state": fix_mojibake(d.get("state")),
                "country": fix_mojibake(d.get("country")),
                "timezone": d.get("timezone"),
                "is_active": d.get("isActive"),
                "has_low_cost_sensor": d.get("hasLowCostSensor"),
                "is_daily_average": d.get("isDailyAverage"),
                "contributors": "; ".join(
                    str(fix_mojibake(c.get("name"))) for c in contributors
                ),
                "current_ts": cur.get("ts"),
                "current_pm25": cur.get("concentration"),
                "current_aqi": cur.get("aqi"),
                "source_url": rec["url"],
            }
        )
        m = rec["measurements"]
        for it in m.get("hourly", []):
            hourly_rows.append(flatten_measurement(rec["slug"], it))
        for it in m.get("daily", []):
            daily_rows.append(flatten_measurement(rec["slug"], it))
        for it in m.get("monthly", []):
            monthly_rows.append(flatten_measurement(rec["slug"], it))

    meas_fields = ["slug", "ts", "aqi", "pm25", "pm25_aqi", "pm10", "o3", "no2", "so2"]
    write_csv(
        PROCESSED / "stations.csv",
        stations_rows,
        list(stations_rows[0].keys()) if stations_rows else ["slug"],
    )
    for name, rows in (
        ("hourly.csv", hourly_rows),
        ("daily.csv", daily_rows),
        ("monthly.csv", monthly_rows),
    ):
        write_csv(PROCESSED / name, rows, meas_fields)

    # --- сводка покрытия ---
    print(f"\nСтанций собрано: {len(records)}")
    slugs = {r["slug"] for r in records}
    for name, rows in (
        ("hourly", hourly_rows),
        ("daily", daily_rows),
        ("monthly", monthly_rows),
    ):
        vals = [r for r in rows if r.get("pm25") is not None]
        print(f"{name}: строк {len(rows)}, с pm25 {len(vals)}, станций с данными {len({r['slug'] for r in vals})}/{len(slugs)}")
    # месяцы: сколько станций с pm25 в каждом месяце
    months: dict[str, int] = {}
    for r in monthly_rows:
        if r.get("pm25") is not None:
            months[r["ts"][:7]] = months.get(r["ts"][:7], 0) + 1
    print("monthly pm25 станций по месяцам:", dict(sorted(months.items())))
    # дни: сколько станций с pm25 в последние дни
    days: dict[str, int] = {}
    for r in daily_rows:
        if r.get("pm25") is not None:
            days[r["ts"][:10]] = days.get(r["ts"][:10], 0) + 1
    last_days = sorted(days.items())[-7:]
    print("daily pm25 станций за последние 7 дат:", dict(last_days))
    deltas = [
        r["pm25"]
        for r in daily_rows
        if r.get("pm25") is not None and r["ts"][:10] in dict(last_days)
    ]
    if deltas:
        print(f"диапазон дневных pm25 за эти даты: {min(deltas):.1f}..{max(deltas):.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1, help="параллельных загрузок")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="только пересобрать CSV")
    args = ap.parse_args()

    STATIONS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    links = station_links()
    print(f"Станций в списке: {len(links)}", flush=True)
    if not links:
        raise SystemExit("Список станций пуст — проверьте data/raw/iqair/map.html")

    if not args.no_fetch:
        if args.force:
            for p in STATIONS_DIR.glob("*.json"):
                p.unlink()
        pending = []
        for i, (slug, url) in enumerate(links, 1):
            if (STATIONS_DIR / f"{slug}.json").exists() and not args.force:
                print(f"[{i:2d}/{len(links)}] {slug}: уже есть", flush=True)
            else:
                pending.append((i, slug, url))
        print(f"Осталось скачать: {len(pending)}", flush=True)

        def job(item: tuple[int, str, str]) -> str:
            i, slug, url = item
            t0 = time.time()
            fetch_station(slug, url, args.delay, args.retries)
            return f"[{i:2d}/{len(links)}] {slug}: ok ({time.time() - t0:.1f}s)"

        from concurrent.futures import ThreadPoolExecutor, as_completed

        if args.workers <= 1:
            for item in pending:
                print(job(item), flush=True)
                time.sleep(args.delay)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(job, it) for it in pending]
                for fut in as_completed(futs):
                    try:
                        print(fut.result(), flush=True)
                    except Exception as e:  # noqa: BLE001
                        print(f"ОШИБКА: {e}", flush=True)

    build_processed()


if __name__ == "__main__":
    main()
