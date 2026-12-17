"""Декодер turbo-stream, который IQAir (React Router single fetch) кладёт в `.data`-ответы.

Формат: плоский массив `A`, значения в котором ссылаются друг на друга индексами.
Ключи вида `{"_1": 2, "_3": 4}` означают: свойство = A[1], значение = A[2] (ссылка).
Отрицательные индексы — маркеры пустых значений. Промисы (`["P", id]`) лежат
отдельными чанками `P<id>:[...]`.

Нам нужна только функция `parse_station_data(text)` — она вытаскивает из ответа
описание станции и массивы измерений hourly/daily/monthly.
"""

from __future__ import annotations

import json
import re
from typing import Any


class _Promise:
    def __init__(self, pid: int) -> None:
        self.pid = pid


class _Tag:
    def __init__(self, tag: str, raw: Any) -> None:
        self.tag = tag
        self.raw = raw


def _split_chunks(text: str) -> list[tuple[int | None, Any]]:
    """Разбирает поток на чанки: основной JSON-массив + `P<id>:<json>` куски."""
    dec = json.JSONDecoder()
    chunks: list[tuple[int | None, Any]] = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        pid: int | None = None
        m = re.match(r"P(\d+):", text[i:])
        if m:
            pid = int(m.group(1))
            i += m.end()
            while i < n and text[i].isspace():
                i += 1
        try:
            val, j = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            # хвост с мусором (например, обрезанный ответ) — просто стоп
            break
        i = j
        chunks.append((pid, val))
    return chunks


def _decode(text: str) -> tuple[Any, dict[int, Any]]:
    chunks = _split_chunks(text)
    arrays = [(pid, v) for pid, v in chunks if isinstance(v, list)]
    if not arrays:
        raise ValueError("no JSON arrays in stream")

    A: list[Any] = []
    offsets: dict[int, int] = {}
    for pid, arr in arrays:
        if pid is not None:
            offsets[pid] = len(A)
        A.extend(arr)

    memo: dict[int, Any] = {}

    def resolve(i: int) -> Any:
        if i < 0:
            return None
        if i in memo:
            return memo[i]
        v = A[i]
        if isinstance(v, int):  # литерал в корневом массиве
            return v
        return dec_val(v, i)

    def dec_val(v: Any, slot: int | None = None) -> Any:
        if v is None or isinstance(v, (bool, str, float)):
            return v
        if isinstance(v, int):
            return None if v < 0 else resolve(v)
        if isinstance(v, dict):
            obj: dict[str, Any] = {}
            if slot is not None:
                memo[slot] = obj
            for k, w in v.items():
                if k.startswith("_"):
                    key = A[int(k[1:])]
                    if isinstance(w, int):
                        obj[key] = None if w < 0 else resolve(w)
                    else:
                        obj[key] = dec_val(w)
                else:
                    obj[k] = dec_val(w)
            return obj
        if isinstance(v, list):
            if len(v) == 2 and isinstance(v[0], str):
                if v[0] == "P":
                    return _Promise(v[1])
                if v[0] == "SingleFetchClassInstance":
                    return _Tag(v[0], resolve(v[1]))
                return _Tag(v[0], v[1])
            arr: list[Any] = []
            if slot is not None:
                memo[slot] = arr
            for x in v:
                if isinstance(x, int):
                    arr.append(None if x < 0 else resolve(x))
                elif isinstance(x, (str, float, bool)) or x is None:
                    arr.append(x)
                else:
                    arr.append(dec_val(x))
            return arr
        return v

    # основной массив всегда первый; его элемент 0 — корневой объект
    root = dec_val(A[0], 0)
    resolved_chunks: dict[int, Any] = {}
    for pid, off in offsets.items():
        resolved_chunks[pid] = resolve(off)
    return root, resolved_chunks


def _find_measurements(chunks: dict[int, Any]) -> dict[str, list]:
    for val in chunks.values():
        if isinstance(val, dict):
            data = val.get("data")
            if isinstance(data, dict) and isinstance(data.get("measurements"), dict):
                meas = data["measurements"]
                if any(k in meas for k in ("hourly", "daily", "monthly")):
                    return meas
        if isinstance(val, dict) and isinstance(val.get("measurements"), dict):
            return val["measurements"]
    raise ValueError("measurements not found in stream")


def parse_station_data(text: str) -> dict[str, Any]:
    """Возвращает {"details": ..., "measurements": {hourly, daily, monthly}}."""
    root, chunks = _decode(text)
    # HTML-страница оборачивает данные в loaderData, а `.data`-ответ — нет
    loader = root["loaderData"] if isinstance(root, dict) and "loaderData" in root else root
    route_key = next(k for k in loader if k.endswith("air-quality.$"))
    route = loader[route_key]
    if isinstance(route, dict) and "details" not in route and isinstance(route.get("data"), dict):
        route = route["data"]  # формат `.data`-ответа
    details = route["details"]
    measurements = _find_measurements(chunks)

    keep = (
        "id",
        "name",
        "city",
        "state",
        "country",
        "countryID",
        "timezone",
        "coordinates",
        "isActive",
        "hasLowCostSensor",
        "isDailyAverage",
        "activeStationsCount",
        "contributors",
        "current",
    )
    station = {k: details.get(k) for k in keep if k in details}
    return {"details": station, "measurements": measurements}
