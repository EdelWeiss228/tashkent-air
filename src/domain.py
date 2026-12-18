"""Граница города Ташкента (OpenStreetMap relation 2216724).

Хранит полигоны в исходных широте/долготе и переводит их в локальные км
проекции проекта; используется всеми скриптами задачи 2, проверками
чувствительности и веб-интерфейсом для домена в границах города.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rbf import KM_PER_DEG_LAT, KM_PER_DEG_LON

ROOT = Path(__file__).resolve().parent.parent
BOUNDARY_FILE = ROOT / "data" / "tashkent_city_boundary.json"


def load_boundary(path: Path | None = None) -> tuple[dict, dict]:
    """Возвращает (GeoJSON-геометрия, метаданные файла)."""
    p = path or BOUNDARY_FILE
    with p.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["geojson"], {k: v for k, v in data.items() if k != "geojson"}


def geojson_polygons(geojson: dict) -> list:
    """Список полигонов; полигон — список колец [внешнее, дырки...]."""
    if geojson.get("type") == "Polygon":
        return [geojson["coordinates"]]
    if geojson.get("type") == "MultiPolygon":
        return geojson["coordinates"]
    raise ValueError(f"Неизвестный тип геометрии: {geojson.get('type')}")


def project_boundary(
    polygons_lonlat: list, lat0: float, lon0: float
) -> list[list[np.ndarray]]:
    """Переводит полигоны из (lon, lat) в локальные км (x, y)."""
    coslat = math.cos(math.radians(lat0))
    out: list[list[np.ndarray]] = []
    for poly in polygons_lonlat:
        rings = []
        for ring in poly:
            a = np.asarray(ring, dtype=float)
            x = (a[:, 0] - lon0) * KM_PER_DEG_LON * coslat
            y = (a[:, 1] - lat0) * KM_PER_DEG_LAT
            rings.append(np.column_stack([x, y]))
        out.append(rings)
    return out


def _ring_contains(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Векторизованный ray casting для одного кольца."""
    x = points[:, 0]
    y = points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    n = len(ring)
    if n < 3:
        return inside
    # кольцо замкнуто (последняя точка == первой), идём по сегментам
    for i in range(n - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        if y1 == y2:
            continue
        cond = (y1 > y) != (y2 > y)
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (x < xint)
    return inside


def points_in_polygons(
    points: np.ndarray, polygons: list[list[np.ndarray]]
) -> np.ndarray:
    """Маска точек, лежащих внутри мультиполигона (с учётом дырок)."""
    pts = np.asarray(points, dtype=float)
    mask = np.zeros(len(pts), dtype=bool)
    for poly in polygons:
        ext = _ring_contains(pts, poly[0])
        for hole in poly[1:]:
            ext &= ~_ring_contains(pts, hole)
        mask |= ext
    return mask


def boundary_bounds_km(
    polygons: list[list[np.ndarray]], pad_km: float = 0.0
) -> tuple[float, float, float, float]:
    pts = np.vstack([ring for poly in polygons for ring in poly])
    return (
        float(pts[:, 0].min() - pad_km),
        float(pts[:, 0].max() + pad_km),
        float(pts[:, 1].min() - pad_km),
        float(pts[:, 1].max() + pad_km),
    )


def _make_grid(
    bounds: tuple[float, float, float, float], n: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    xmin, xmax, ymin, ymax = bounds
    gx = np.linspace(xmin, xmax, n)
    gy = np.linspace(ymin, ymax, n)
    gxx, gyy = np.meshgrid(gx, gy)
    grid = np.column_stack([gxx.ravel(), gyy.ravel()])
    return grid, (gxx, gyy), (n, n)


def build_city_domain(
    origin: tuple[float, float],
    grid_n: int = 80,
    cand_step: int = 2,
    pad_km: float = 0.3,
) -> dict:
    """Домен в границах города: сетка и кандидаты только внутри полигона.

    origin — (lat0, lon0) той же локальной проекции, что и у станций.
    Возвращает словарь с full-сеткой (для картинок), маской, сеткой и
    кандидатами внутри полигона, полигонами в км и границами.
    """
    lat0, lon0 = float(origin[0]), float(origin[1])
    geojson, meta = load_boundary()
    polygons_ll = geojson_polygons(geojson)
    polygons_xy = project_boundary(polygons_ll, lat0, lon0)
    bounds = boundary_bounds_km(polygons_xy, pad_km)
    grid_full, mesh, shape = _make_grid(bounds, grid_n)
    mask = points_in_polygons(grid_full, polygons_xy)
    grid = grid_full[mask]
    cand_full = grid_full.reshape(grid_n, grid_n, 2)[
        ::cand_step, ::cand_step
    ].reshape(-1, 2)
    candidates = cand_full[points_in_polygons(cand_full, polygons_xy)]
    return {
        "kind": "city",
        "geojson": geojson,
        "meta": meta,
        "polygons_xy": polygons_xy,
        "bounds": bounds,
        "grid_full": grid_full,
        "mesh": mesh,
        "shape": shape,
        "mask": mask,
        "grid": grid,
        "candidates": candidates,
        "pad_km": pad_km,
        "grid_n": grid_n,
        "cand_step": cand_step,
    }


def build_rect_domain(
    stations_xy: np.ndarray,
    grid_n: int = 60,
    cand_step: int = 2,
    pad_km: float = 1.5,
) -> dict:
    """Прямоугольный домен bbox станций + pad (для сравнения/старых прогонов)."""
    xy = np.asarray(stations_xy, dtype=float)
    bounds = (
        float(xy[:, 0].min() - pad_km),
        float(xy[:, 0].max() + pad_km),
        float(xy[:, 1].min() - pad_km),
        float(xy[:, 1].max() + pad_km),
    )
    grid_full, mesh, shape = _make_grid(bounds, grid_n)
    cand_full = grid_full.reshape(grid_n, grid_n, 2)[
        ::cand_step, ::cand_step
    ].reshape(-1, 2)
    return {
        "kind": "rect",
        "geojson": None,
        "meta": None,
        "polygons_xy": None,
        "bounds": bounds,
        "grid_full": grid_full,
        "mesh": mesh,
        "shape": shape,
        "mask": np.ones(len(grid_full), dtype=bool),
        "grid": grid_full,
        "candidates": cand_full,
        "pad_km": pad_km,
        "grid_n": grid_n,
        "cand_step": cand_step,
    }


def build_domain(
    stations_xy: np.ndarray,
    origin: tuple[float, float],
    kind: str = "city",
    grid_n: int | None = None,
    cand_step: int = 2,
    pad_km: float | None = None,
) -> dict:
    """Единая точка входа: kind='city' (полигон) или 'rect' (bbox станций)."""
    if kind == "city":
        return build_city_domain(
            origin,
            grid_n=grid_n or 80,
            cand_step=cand_step,
            pad_km=0.3 if pad_km is None else pad_km,
        )
    if kind == "rect":
        return build_rect_domain(
            stations_xy,
            grid_n=grid_n or 60,
            cand_step=cand_step,
            pad_km=1.5 if pad_km is None else pad_km,
        )
    raise ValueError(f"Неизвестный тип домена: {kind}")
