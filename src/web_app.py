#!/usr/bin/env python3
"""Веб-интерфейс: поле PM2.5 Ташкента и оптимальное размещение новых датчиков.

Сервер на стандартной библиотеке (ThreadingHTTPServer) + numpy/scipy.
Отдаёт статическую страницу с Leaflet и JSON API:

  GET /api/meta   — параметры снимка, станции, границы, defaults
  GET /api/state  — поле PM2.5, дисперсия и размещение для (k, s, lam, refine)

Жадный выбор кэшируется по (s, lam) до K_MAX точек, поэтому изменение k
отдаётся мгновенно; уточнение L-BFGS-B считается по запросу и тоже кэшируется.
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
from rbf import (  # noqa: E402
    KM_PER_DEG_LAT,
    KM_PER_DEG_LON,
    kernel,
    loo_tikhonov,
    project_km,
    solve_tikhonov_qr,
    variance_field,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
STATIC_DIR = ROOT / "web" / "static"
SNAPSHOT_FILE = "snapshot_daily_2026-12-09_2026-12-15.csv"

K_MAX = 15
DEFAULT_K = 5
DEFAULT_S = 5.75
DEFAULT_LAM = 0.001
S_MIN, S_MAX = 1.0, 100.0
LAM_MIN, LAM_MAX = 1e-8, 1.0

PAD_KM = 1.5
GRID_OPT = 60
GRID_FIELD = 100
CAND_STEP = 2
REFINE_MAXITER = 200


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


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

        # домен оптимизации: bbox станций + 1.5 км
        self.xmin = float(self.xy[:, 0].min() - PAD_KM)
        self.xmax = float(self.xy[:, 0].max() + PAD_KM)
        self.ymin = float(self.xy[:, 1].min() - PAD_KM)
        self.ymax = float(self.xy[:, 1].max() + PAD_KM)

        self.opt_grid, self.opt_shape = self._make_grid(GRID_OPT)
        self.field_grid, self.field_shape = self._make_grid(GRID_FIELD)
        self.candidates = self.opt_grid.reshape(GRID_OPT, GRID_OPT, 2)[
            ::CAND_STEP, ::CAND_STEP
        ].reshape(-1, 2)

        self.greedy_cache: dict[tuple[float, float], dict] = {}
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

    def get_greedy(self, s: float, lam: float) -> dict:
        s_n, lam_n = self.normalize_params(s, lam)
        key = (s_n, lam_n)
        with self.lock:
            cached = self.greedy_cache.get(key)
            if cached is not None:
                return cached

        t_start = time.time()
        Phi = kernel(self.xy, self.xy, s_n)
        loo_rmse = float(loo_tikhonov(Phi, self.y, np.array([lam_n]))[0])
        chosen, history = self._run_greedy(s_n, lam_n)
        entry = {
            "s_km": s_n,
            "lambda": lam_n,
            "loo_rmse": loo_rmse,
            "chosen": chosen,
            "history": history,
            "compute_s": time.time() - t_start,
        }
        with self.lock:
            if len(self.greedy_cache) >= 24:
                self.greedy_cache.pop(next(iter(self.greedy_cache)))
            self.greedy_cache[key] = entry
        print(
            f"[greedy] s={s_n:g} км, λ={lam_n:.4g}: LOO RMSE={loo_rmse:.4f}, "
            f"Σσ²={history[0]:.2f}->{history[K_MAX]:.2f}, {entry['compute_s']:.2f} c",
            flush=True,
        )
        return entry

    def _run_greedy(self, s: float, lam: float):
        """Точный жадный выбор K_MAX точек (rank-one формула прироста)."""
        design = self.xy.copy()
        avail = self.candidates.copy()
        M = len(self.opt_grid)
        chosen = []

        A = kernel(design, design, s) + lam * np.eye(len(design))
        B = kernel(design, self.opt_grid, s)
        cf = cho_factor(A, lower=True)
        v0 = cho_solve(cf, B)
        history = [float(M - np.sum(B * v0))]

        for _ in range(K_MAX):
            if len(avail) == 0:
                break
            Kdc = kernel(design, avail, s)
            H = kernel(avail, self.opt_grid, s)
            Q = cho_solve(cf, Kdc)
            sden = 1.0 + lam - np.sum(Kdc * Q, axis=0)
            diff = H - Q.T @ B
            dec = np.sum(diff * diff, axis=1) / sden
            best = int(np.argmax(dec))
            best_xy = avail[best].copy()
            chosen.append(best_xy)
            design = np.vstack([design, best_xy])
            avail = np.delete(avail, best, axis=0)

            A = kernel(design, design, s) + lam * np.eye(len(design))
            B = kernel(design, self.opt_grid, s)
            cf = cho_factor(A, lower=True)
            v = cho_solve(cf, B)
            history.append(float(M - np.sum(B * v)))

        return np.asarray(chosen), np.asarray(history)

    def get_refined(self, s: float, lam: float, k: int, greedy: dict) -> dict:
        s_n, lam_n = self.normalize_params(s, lam)
        key = (s_n, lam_n, k)
        with self.lock:
            cached = self.refine_cache.get(key)
            if cached is not None:
                return cached

        t_start = time.time()
        init = greedy["chosen"][:k]

        def obj(z):
            pts = z.reshape(k, 2)
            design = np.vstack([self.xy, pts])
            return float(variance_field(design, self.opt_grid, s_n, lam_n).sum())

        bounds = [
            (self.xmin, self.xmax),
            (self.ymin, self.ymax),
        ] * k
        res = minimize(
            obj,
            init.ravel(),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": REFINE_MAXITER, "ftol": 1e-10},
        )
        pts = np.asarray(res.x, dtype=float).reshape(k, 2)
        entry = {
            "points": pts,
            "obj_before": float(greedy["history"][k]),
            "obj_after": float(res.fun),
            "success": bool(res.success),
            "nit": int(getattr(res, "nit", 0)),
            "message": str(getattr(res, "message", "")),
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
        greedy = self.get_greedy(s_n, lam_n)
        k = int(clamp(int(k), 1, K_MAX))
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
        field_vals = kernel(self.field_grid, self.xy, s_n) @ w

        # апостериорная дисперсия после добавления активных точек
        design = np.vstack([self.xy, active_pts])
        var_vals = variance_field(design, self.opt_grid, s_n, lam_n)
        var_show = np.clip(var_vals, 0.0, None)

        # границы картинок
        b = self.bounds()
        field_np = np.asarray(field_vals, dtype=float)
        var_np = np.asarray(var_show, dtype=float)

        points = [
            self._point_info(p, i) for i, p in enumerate(active_pts)
        ]
        greedy_points = [
            self._point_info(p, i) for i, p in enumerate(greedy_pts)
        ]

        out = {
            "k": k,
            "k_max": K_MAX,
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
                "min": round(float(field_np.min()), 3),
                "max": round(float(field_np.max()), 3),
                "values": np.round(field_np, 3).tolist(),
            },
            "variance": {
                "width": GRID_OPT,
                "height": GRID_OPT,
                "lat_min": b["lat_min"],
                "lat_max": b["lat_max"],
                "lon_min": b["lon_min"],
                "lon_max": b["lon_max"],
                "min": round(float(var_np.min()), 6),
                "max": round(float(var_np.max()), 6),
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
            "k_max": K_MAX,
            "s_default": DEFAULT_S,
            "s_min": S_MIN,
            "s_max": S_MAX,
            "lam_default": DEFAULT_LAM,
            "lam_min": LAM_MIN,
            "lam_max": LAM_MAX,
            "grid": {
                "opt": GRID_OPT,
                "field": GRID_FIELD,
                "pad_km": PAD_KM,
                "candidates": int(len(self.candidates)),
            },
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
            self._send_json({"ok": True, "snapshot": MODEL.snapshot})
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
            if not (1 <= k <= K_MAX):
                self._send_json({"error": f"k должно быть целым в диапазоне 1..{K_MAX}"}, 400)
                return
            if not (S_MIN <= s <= S_MAX) or not math.isfinite(s):
                self._send_json({"error": f"s должно быть в диапазоне {S_MIN:g}..{S_MAX:g} км"}, 400)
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
        f"сетка оптимизации {GRID_OPT}×{GRID_OPT}, поле {GRID_FIELD}×{GRID_FIELD}",
        flush=True,
    )
    if not args.no_warm:
        MODEL.get_greedy(DEFAULT_S, DEFAULT_LAM)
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
