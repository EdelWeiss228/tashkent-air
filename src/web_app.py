#!/usr/bin/env python3
"""Веб-интерфейс: поле PM2.5 Ташкента и оптимальное размещение новых датчиков.

Сервер на стандартной библиотеке (ThreadingHTTPServer) + numpy/scipy.
Домен расчётов — границы города Ташкента (OpenStreetMap relation 2216724),
точки сетки и кандидаты отбираются внутри полигона города.

Отдаёт статическую страницу с Leaflet и JSON API:

  GET /api/meta   — параметры снимка, станции, границы, defaults
  GET /api/state  — поле PM2.5, дисперсия и размещение для (k, s, lam, refine)

Жадный выбор кэшируется по (s, lam) и наращивается инкрементально (rank-one
обновления), без искусственного ограничения на k: доступно до числа
кандидатов в границах города. Уточнение L-BFGS-B считается по запросу,
кэшируется и использует аналитический градиент.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domain import (  # noqa: E402
    boundary_bounds_km,
    geojson_polygons,
    load_boundary,
    points_in_polygons,
    project_boundary,
)
from rbf import (  # noqa: E402
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    kernel,
    loo_tikhonov,
    project_km,
    solve_tikhonov_qr,
    total_variance,
    total_variance_and_grad,
    variance_field,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
STATIC_DIR = ROOT / "web" / "static"
SNAPSHOT_FILE = "snapshot_daily_2026-12-09_2026-12-15.csv"

DEFAULT_K = 5
DEFAULT_S = 5.75
DEFAULT_LAM = 0.001
S_MIN, S_MAX = 1.0, 100.0
LAM_MIN, LAM_MAX = 1e-8, 1.0

DOMAIN_PAD_KM = 0.3
GRID_OPT = 80
GRID_FIELD = 100
CAND_STEP = 2
REFINE_MAXITER = 200


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class _GreedyCursor:
    """Инкрементальное состояние точного жадного выбора.

    Хранит A^{-1} дизайна, условные ковариации и остатки поля на кандидатах,
    поэтому каждый следующий шаг стоит O(N²C + C·M), а не пересчёт с нуля.
    """

    def __init__(self, model: "Model", s: float, lam: float) -> None:
        self.key = (s, lam)
        self.model = model
        self.s = s
        self.lam = lam
        xy = model.xy
        grid = model.opt_grid  # только точки внутри границы города
        n = len(xy)
        M = len(grid)

        A = kernel(xy, xy, s) + lam * np.eye(n)
        cf = cho_factor(A, lower=True)
        self.Ainv = cho_solve(cf, np.eye(n))
        B = kernel(xy, grid, s)
        v = self.Ainv @ B

        self.avail = model.candidates.copy()
        self.Kdc = kernel(xy, self.avail, s)
        self.Diff = kernel(self.avail, grid, s) - self.Kdc.T @ v
        self.sden = 1.0 + lam - np.sum(self.Kdc * (self.Ainv @ self.Kdc), axis=0)
        self.history = [float(M - np.sum(B * v))]
        self.chosen: list[np.ndarray] = []

    def extend(self, k_needed: int) -> None:
        while len(self.chosen) < k_needed and len(self.avail) > 0:
            dec = np.sum(self.Diff * self.Diff, axis=1) / np.maximum(self.sden, 1e-18)
            best = int(np.argmax(dec))
            self.chosen.append(self.avail[best].copy())
            self.history.append(self.history[-1] - float(dec[best]))

            b_star = self.Kdc[:, best].copy()
            schn = max(float(self.sden[best]), 1e-15)
            yrow = self.Diff[best] / schn
            a = self.Ainv @ b_star

            mask = np.ones(len(self.avail), dtype=bool)
            mask[best] = False
            self.avail = self.avail[mask]
            self.Kdc = self.Kdc[:, mask]
            self.Diff = self.Diff[mask]
            self.sden = self.sden[mask]
            if len(self.avail) == 0:
                break

            cov = (
                kernel(self.avail, self.chosen[-1][None, :], self.s)[:, 0]
                - self.Kdc.T @ a
            )
            self.Diff -= cov[:, None] * yrow[None, :]
            self.sden -= cov * cov / schn

            N = self.Ainv.shape[0]
            Ainv_new = np.empty((N + 1, N + 1))
            Ainv_new[:N, :N] = self.Ainv + np.outer(a, a) / schn
            Ainv_new[:N, N] = -a / schn
            Ainv_new[N, :N] = -a / schn
            Ainv_new[N, N] = 1.0 / schn
            self.Ainv = Ainv_new

            newrow = kernel(self.chosen[-1][None, :], self.avail, self.s)[0]
            self.Kdc = np.vstack([self.Kdc, newrow[None, :]])


class Model:
    """Данные снимка и кэшируемые расчёты поля/размещения."""

    def __init__(self) -> None:
        path = DATA_DIR / SNAPSHOT_FILE
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise RuntimeError(f"Пустой снимок: {path}")

        lat = np.array([float(r["lat"]) for r in rows])
        lon = np.array([float(r["lon"]) for r in rows])
        y = np.array([float(r["pm25"]) for r in rows])
        x, yk, origin = project_km(lat, lon)
        lat0, lon0 = float(origin[0]), float(origin[1])

        self.snapshot = SNAPSHOT_FILE.replace("snapshot_", "").replace(".csv", "")
        self.rows = rows
        self.lat = lat
        self.lon = lon
        self.y = y
        self.xy = np.column_stack([x, yk])
        self.lat0 = lat0
        self.lon0 = lon0
        self.cos_lat0 = math.cos(math.radians(lat0))

        self.stations = [
            {
                "slug": r["slug"],
                "name": r["name"],
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "pm25": float(r["pm25"]),
            }
            for r in rows
        ]

        # домен: официальная граница города Ташкента (OSM relation 2216724)
        self.boundary_geojson, self.boundary_meta = load_boundary()
        self.boundary_polygons_lonlat = geojson_polygons(self.boundary_geojson)
        self.polygons_xy = project_boundary(
            self.boundary_polygons_lonlat, lat0, lon0
        )
        self.xmin, self.xmax, self.ymin, self.ymax = boundary_bounds_km(
            self.polygons_xy, DOMAIN_PAD_KM
        )

        self.opt_grid_full, self.opt_shape = self._make_grid(GRID_OPT)
        self.opt_mask = points_in_polygons(self.opt_grid_full, self.polygons_xy)
        self.opt_grid = self.opt_grid_full[self.opt_mask]

        self.field_grid_full, self.field_shape = self._make_grid(GRID_FIELD)
        self.field_mask = points_in_polygons(self.field_grid_full, self.polygons_xy)

        cand_full = self.opt_grid_full.reshape(GRID_OPT, GRID_OPT, 2)[
            ::CAND_STEP, ::CAND_STEP
        ].reshape(-1, 2)
        self.candidates = cand_full[
            points_in_polygons(cand_full, self.polygons_xy)
        ]

        self.k_max = int(len(self.candidates))
        self.greedy_cache: dict[tuple[float, float], dict] = {}
        self.active_greedy: _GreedyCursor | None = None
        self.refine_cache: dict[tuple[float, float, int], dict] = {}
        self.lock = threading.RLock()

    # ------------------------------------------------------------ геометрия
    def _make_grid(self, n: int):
        gx = np.linspace(self.xmin, self.xmax, n)
        gy = np.linspace(self.ymin, self.ymax, n)
        gxx, gyy = np.meshgrid(gx, gy)
        grid = np.column_stack([gxx.ravel(), gyy.ravel()])
        return grid, (n, n)

    def _xy_to_latlon(self, pt) -> tuple[float, float]:
        x, y = float(pt[0]), float(pt[1])
        lat = self.lat0 + y / KM_PER_DEG_LAT
        lon = self.lon0 + x / (KM_PER_DEG_LON * self.cos_lat0)
        return lat, lon

    def _to_latlon(self, x: float, y: float) -> tuple[float, float]:
        return self._xy_to_latlon((x, y))

    def bounds(self) -> dict:
        lat_s, lon_w = self._to_latlon(self.xmin, self.ymin)
        lat_n, lon_e = self._to_latlon(self.xmax, self.ymax)
        return {
            "lat_min": lat_s,
            "lat_max": lat_n,
            "lon_min": lon_w,
            "lon_max": lon_e,
        }

    # ------------------------------------------------------------ расчёты
    @staticmethod
    def normalize_params(s: float, lam: float) -> tuple[float, float]:
        s_n = round(clamp(float(s), S_MIN, S_MAX), 4)
        lam_n = float(f"{clamp(float(lam), LAM_MIN, LAM_MAX):.6g}")
        return s_n, lam_n

    def get_greedy(self, s: float, lam: float, k_needed: int) -> dict:
        s_n, lam_n = self.normalize_params(s, lam)
        key = (s_n, lam_n)
        k_needed = int(clamp(int(k_needed), 1, self.k_max))
        with self.lock:
            entry = self.greedy_cache.get(key)
            if entry is None:
                t0 = time.time()
                Phi = kernel(self.xy, self.xy, s_n)
                loo_rmse = float(loo_tikhonov(Phi, self.y, np.array([lam_n]))[0])
                entry = {
                    "s_km": s_n,
                    "lambda": lam_n,
                    "loo_rmse": loo_rmse,
                    "chosen": np.empty((0, 2)),
                    "history": [],
                    "compute_s": 0.0,
                }
                print(
                    f"[greedy] новая пара s={s_n:g} км, λ={lam_n:.4g}: "
                    f"LOO RMSE={loo_rmse:.4f}, {time.time() - t0:.2f} c",
                    flush=True,
                )
            if len(entry["history"]) > k_needed:
                return entry

            t_start = time.time()
            if self.active_greedy is not None and self.active_greedy.key == key:
                cursor = self.active_greedy
            else:
                cursor = _GreedyCursor(self, s_n, lam_n)
                self.active_greedy = cursor
            cursor.extend(k_needed)
            entry["chosen"] = np.asarray(cursor.chosen, dtype=float)
            entry["history"] = list(cursor.history)
            entry["compute_s"] = entry.get("compute_s", 0.0) + time.time() - t_start
            self.greedy_cache[key] = entry
            while len(self.greedy_cache) > 24:
                victim = next(k for k in self.greedy_cache if k != key)
                self.greedy_cache.pop(victim)
            print(
                f"[greedy] s={s_n:g} км, λ={lam_n:.4g}: k={len(cursor.chosen)}, "
                f"Σσ²={cursor.history[0]:.2f}->{cursor.history[k_needed]:.2f}, "
                f"{entry['compute_s']:.2f} c",
                flush=True,
            )
            return entry

    def _refine_fg(self, z: np.ndarray, k: int, s: float, lam: float):
        """Σσ² и аналитический градиент по координатам новых точек."""
        pts = z.reshape(k, 2)
        return total_variance_and_grad(self.xy, pts, self.opt_grid, s, lam)

    def get_refined(self, s: float, lam: float, k: int, greedy: dict) -> dict:
        s_n, lam_n = self.normalize_params(s, lam)
        key = (s_n, lam_n, k)
        with self.lock:
            cached = self.refine_cache.get(key)
            if cached is not None:
                return cached

        t_start = time.time()
        init = greedy["chosen"][:k]

        bounds = [
            (self.xmin, self.xmax),
            (self.ymin, self.ymax),
        ] * k
        res = minimize(
            self._refine_fg,
            init.ravel(),
            args=(k, s_n, lam_n),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": REFINE_MAXITER, "ftol": 1e-10},
        )
        pts = np.asarray(res.x, dtype=float).reshape(k, 2)
        inside_mask = points_in_polygons(pts, self.polygons_xy)
        snapped = int((~inside_mask).sum())
        if snapped:
            # L-BFGS-B видит только прямоугольные bounds; точки, вышедшие
            # за полигон, возвращаем в ближайшего кандидата внутри города.
            for i in np.where(~inside_mask)[0]:
                d = np.linalg.norm(self.candidates - pts[i], axis=1)
                pts[i] = self.candidates[int(np.argmin(d))]
        pure_after = total_variance(
            np.vstack([self.xy, pts]), self.opt_grid, s_n, lam_n
        )
        greedy_after = float(greedy["history"][k])
        used_greedy = False
        if not np.isfinite(pure_after) or pure_after >= greedy_after:
            # проекция не улучшила жадный результат — оставляем жадный
            pts = np.asarray(greedy["chosen"][:k], dtype=float).copy()
            pure_after = greedy_after
            used_greedy = True
        inside_n = int(points_in_polygons(pts, self.polygons_xy).sum())
        entry = {
            "points": pts,
            "obj_before": greedy_after,
            "obj_after": float(pure_after),
            "success": bool(res.success) and not used_greedy,
            "nit": int(getattr(res, "nit", 0)),
            "message": str(getattr(res, "message", "")),
            "inside": inside_n,
            "snapped": snapped,
            "used_greedy": used_greedy,
            "compute_s": time.time() - t_start,
        }
        with self.lock:
            if len(self.refine_cache) >= 48:
                self.refine_cache.pop(next(iter(self.refine_cache)))
            self.refine_cache[key] = entry
        print(
            f"[refine] k={k}, s={s_n:g}, λ={lam_n:.4g}: "
            f"Σσ² {entry['obj_before']:.3f}->{entry['obj_after']:.3f}, "
            f"success={entry['success']}, nit={entry['nit']}, {entry['compute_s']:.2f} c",
            flush=True,
        )
        return entry

    def _point_info(self, pt, index: int) -> dict:
        p = np.asarray(pt, dtype=float)
        lat, lon = self._xy_to_latlon(p)
        d = np.linalg.norm(self.xy - p[None, :], axis=1)
        j = int(np.argmin(d))
        return {
            "index": index + 1,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "x_km": round(float(p[0]), 4),
            "y_km": round(float(p[1]), 4),
            "nearest_name": self.stations[j]["name"],
            "nearest_slug": self.stations[j]["slug"],
            "nearest_km": round(float(d[j]), 2),
        }

    def state(self, k: int, s: float, lam: float, refine: bool) -> dict:
        s_n, lam_n = self.normalize_params(s, lam)
        t_start = time.time()
        k = int(clamp(int(k), 1, self.k_max))
        greedy = self.get_greedy(s_n, lam_n, k)
        hist = greedy["history"]

        greedy_pts = greedy["chosen"][:k]
        refine_info = None
        if refine:
            refine_info = self.get_refined(s_n, lam_n, k, greedy)
            active_pts = refine_info["points"]
            total_after = refine_info["obj_after"]
        else:
            active_pts = greedy_pts
            total_after = float(hist[k])

        # поле PM2.5 при текущих s, λ
        Phi = kernel(self.xy, self.xy, s_n)
        w = solve_tikhonov_qr(Phi, self.y, lam_n)
        field_vals = kernel(self.field_grid_full, self.xy, s_n) @ w
        field_inside = field_vals[self.field_mask]

        # апостериорная дисперсия после добавления активных точек
        design = np.vstack([self.xy, active_pts])
        var_vals = variance_field(design, self.opt_grid_full, s_n, lam_n)
        var_show = np.clip(var_vals, 0.0, None)
        var_inside = var_show[self.opt_mask]

        # границы картинок
        b = self.bounds()
        field_np = np.asarray(field_vals, dtype=float)
        var_np = np.asarray(var_show, dtype=float)

        points = [self._point_info(p, i) for i, p in enumerate(active_pts)]
        greedy_points = [self._point_info(p, i) for i, p in enumerate(greedy_pts)]

        out = {
            "k": k,
            "k_max": self.k_max,
            "s_km": s_n,
            "lambda": lam_n,
            "refine": {
                "enabled": bool(refine_info is not None),
                "success": bool(refine_info["success"]) if refine_info else None,
                "nit": refine_info["nit"] if refine_info else None,
                "obj_before": round(refine_info["obj_before"], 4) if refine_info else None,
                "obj_after": round(refine_info["obj_after"], 4) if refine_info else None,
                "delta_pct": (
                    round(
                        100.0
                        * (refine_info["obj_before"] - refine_info["obj_after"])
                        / refine_info["obj_before"],
                        3,
                    )
                    if refine_info
                    else None
                ),
                "inside": refine_info["inside"] if refine_info else None,
                "snapped": refine_info["snapped"] if refine_info else None,
                "used_greedy": refine_info["used_greedy"] if refine_info else None,
            },
            "loo_rmse": round(float(greedy["loo_rmse"]), 6),
            "history": [round(float(v), 4) for v in hist],
            "total_variance_base": round(float(hist[0]), 4),
            "greedy_total": round(float(hist[k]), 4),
            "total_variance": round(float(total_after), 4),
            "reduction_pct": round(100.0 * (1.0 - total_after / hist[0]), 2),
            "points": points,
            "greedy_points": greedy_points,
            "field": {
                "width": GRID_FIELD,
                "height": GRID_FIELD,
                "lat_min": b["lat_min"],
                "lat_max": b["lat_max"],
                "lon_min": b["lon_min"],
                "lon_max": b["lon_max"],
                "min": round(float(field_inside.min()), 3),
                "max": round(float(field_inside.max()), 3),
                "values": np.round(field_np, 3).tolist(),
            },
            "variance": {
                "width": GRID_OPT,
                "height": GRID_OPT,
                "lat_min": b["lat_min"],
                "lat_max": b["lat_max"],
                "lon_min": b["lon_min"],
                "lon_max": b["lon_max"],
                "min": round(float(var_inside.min()), 6),
                "max": round(float(var_inside.max()), 6),
                "values": np.round(var_np, 6).tolist(),
            },
            "compute_ms": round((time.time() - t_start) * 1000.0, 1),
        }
        return out

    def meta(self) -> dict:
        b = self.bounds()
        return {
            "snapshot": self.snapshot,
            "n_stations": len(self.stations),
            "k_default": DEFAULT_K,
            "k_max": self.k_max,
            "s_default": DEFAULT_S,
            "s_min": S_MIN,
            "s_max": S_MAX,
            "lam_default": DEFAULT_LAM,
            "lam_min": LAM_MIN,
            "lam_max": LAM_MAX,
            "grid": {
                "opt": GRID_OPT,
                "field": GRID_FIELD,
                "candidates": self.k_max,
                "inside_points": int(self.opt_mask.sum()),
            },
            "domain": {
                "name": self.boundary_meta.get("display_name", "Toshkent"),
                "source": self.boundary_meta.get("source"),
                "osm_type": self.boundary_meta.get("osm_type"),
                "osm_id": self.boundary_meta.get("osm_id"),
                "licence": self.boundary_meta.get("licence"),
                "pad_km": DOMAIN_PAD_KM,
                "opt_grid": GRID_OPT,
                "field_grid": GRID_FIELD,
                "candidates": self.k_max,
                "inside_points": int(self.opt_mask.sum()),
            },
            "boundary": self.boundary_geojson,
            "bounds": b,
            "stations": self.stations,
            "default_rmse_reference": 4.9177,
        }


MODEL: Model | None = None


def json_bytes(obj, gzip_ok: bool) -> tuple[bytes, dict]:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
    }
    if gzip_ok and len(raw) > 1024:
        raw = gzip.compress(raw, compresslevel=5)
        headers["Content-Encoding"] = "gzip"
    return raw, headers


class Handler(BaseHTTPRequestHandler):
    server_version = "TashkentAirWeb/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # краткий лог без query-шума
        print(f"[http] {self.address_string()} {fmt % args}", flush=True)

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def _send(self, status: int, body: bytes, headers: dict):
        try:
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def _send_json(self, obj, status: int = 200):
        gzip_ok = "gzip" in (self.headers.get("Accept-Encoding") or "")
        body, headers = json_bytes(obj, gzip_ok)
        self._send(status, body, headers)

    def _send_file(self, path: Path):
        try:
            raw = path.read_bytes()
        except OSError:
            self._send_json({"error": "Файл не найден"}, 404)
            return
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif path.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif path.suffix == ".txt":
            ctype = "text/plain; charset=utf-8"
        headers = {"Content-Type": ctype, "Cache-Control": "no-cache"}
        gzip_ok = "gzip" in (self.headers.get("Accept-Encoding") or "")
        body = raw
        if gzip_ok and len(raw) > 1024 and path.suffix in {".html", ".js", ".css", ".svg"}:
            body = gzip.compress(raw, compresslevel=5)
            headers["Content-Encoding"] = "gzip"
        self._send(200, body, headers)

    def _serve_static(self, rel: str):
        base = STATIC_DIR.resolve()
        target = (base / rel).resolve()
        if not (str(target) == str(base) or str(target).startswith(str(base) + os.sep)):
            self._send_json({"error": "Запрещённый путь"}, 403)
            return
        if not target.is_file():
            self._send_json({"error": "Файл не найден"}, 404)
            return
        self._send_file(target)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if MODEL is None:
            self._send_json({"error": "Сервер не инициализирован"}, 503)
            return
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(STATIC_DIR / "index.html")
            return
        if path == "/favicon.ico":
            self._send(204, b"", {})
            return
        if path.startswith("/static/"):
            rel = unquote(path[len("/static/"):])
            self._serve_static(rel)
            return
        if path == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "snapshot": MODEL.snapshot,
                    "k_max": MODEL.k_max,
                    "domain": "tashkent_city_boundary",
                }
            )
            return
        if path == "/api/meta":
            self._send_json(MODEL.meta())
            return
        if path == "/api/state":
            qs = parse_qs(parsed.query)
            try:
                k = int(qs.get("k", [str(DEFAULT_K)])[0])
                s = float(qs.get("s", [str(DEFAULT_S)])[0])
                lam = float(qs.get("lam", [str(DEFAULT_LAM)])[0])
                refine = qs.get("refine", ["0"])[0].lower() in {"1", "true", "yes", "on"}
            except (TypeError, ValueError) as e:
                self._send_json({"error": f"Некорректные параметры: {e}"}, 400)
                return
            if not (1 <= k <= MODEL.k_max):
                self._send_json(
                    {
                        "error": (
                            f"k должно быть целым в диапазоне 1..{MODEL.k_max} "
                            "(число кандидатов в границах города)"
                        )
                    },
                    400,
                )
                return
            if not (S_MIN <= s <= S_MAX) or not math.isfinite(s):
                self._send_json(
                    {"error": f"s должно быть в диапазоне {S_MIN:g}..{S_MAX:g} км"}, 400
                )
                return
            if not (LAM_MIN <= lam <= LAM_MAX) or not math.isfinite(lam):
                self._send_json(
                    {"error": f"λ должно быть в диапазоне {LAM_MIN:g}..{LAM_MAX:g}"}, 400
                )
                return
            try:
                result = MODEL.state(k, s, lam, refine)
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                self._send_json({"error": f"Ошибка расчёта: {e}"}, 500)
                return
            self._send_json(result)
            return

        self._send_json({"error": "Не найдено"}, 404)


def main() -> None:
    global MODEL
    ap = argparse.ArgumentParser(description="Веб-интерфейс PM2.5 Ташкента")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-warm", action="store_true", help="не считать стартовый кэш")
    args = ap.parse_args()

    t0 = time.time()
    MODEL = Model()
    print(
        f"Данные: {len(MODEL.stations)} станций, снимок {MODEL.snapshot}; "
        f"домен: границы Ташкента (OSM {MODEL.boundary_meta.get('osm_type')} "
        f"{MODEL.boundary_meta.get('osm_id')}), "
        f"сетка {GRID_OPT}×{GRID_OPT}, внутри границы {int(MODEL.opt_mask.sum())} точек, "
        f"кандидатов {MODEL.k_max}, поле {GRID_FIELD}×{GRID_FIELD}",
        flush=True,
    )
    if not args.no_warm:
        MODEL.get_greedy(DEFAULT_S, DEFAULT_LAM, DEFAULT_K)
        print(f"Прогрев кэша за {time.time() - t0:.2f} c", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"Веб-интерфейс: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Остановка сервера", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
