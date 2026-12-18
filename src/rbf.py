"""Ядро численных методов проекта (RBF, Тихонов, LOO-CV, размещение датчиков)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320


def project_km(lat, lon):
    """Перевод широты/долготы в локальные километры (равнопромежуточная проекция)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    x = (lon - lon0) * KM_PER_DEG_LON * np.cos(np.deg2rad(lat0))
    y = (lat - lat0) * KM_PER_DEG_LAT
    return x, y, (lat0, lon0)


def kernel(xy_a: np.ndarray, xy_b: np.ndarray, s: float) -> np.ndarray:
    """Матрица Гауссова RBF: φ(r) = exp(-r² / (2 s²)), расстояния в км."""
    d2 = ((xy_a[:, None, :] - xy_b[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-d2 / (2.0 * s * s))


def solve_tikhonov_qr(Phi: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """min_w ||Φw - y||² + λ||w||² через QR расширенной системы [Φ; √λ I]."""
    n = Phi.shape[1]
    if lam <= 0:
        return np.linalg.lstsq(Phi, y, rcond=None)[0]
    A = np.vstack([Phi, np.sqrt(lam) * np.eye(n)])
    b = np.concatenate([y, np.zeros(n)])
    q, r = np.linalg.qr(A, mode="reduced")
    return np.linalg.solve(r, q.T @ b)


def solve_tikhonov_normal(Phi: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """То же через нормальные уравнения (для демонстрации потери точности)."""
    n = Phi.shape[1]
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(n), Phi.T @ y)


def loo_tikhonov(
    Phi: np.ndarray, y: np.ndarray, lams: np.ndarray, return_preds: bool = False
):
    """Leave-one-out CV для Тихонова.

    Для каждого фолда считается SVD обучающей подматрицы (один раз на все λ).
    Возвращает rmse (len(lams),) и, опционально, матрицу предсказаний (n, len(lams)).
    """
    n = len(y)
    errs = np.empty((n, len(lams)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(n):
            mask = np.arange(n) != i
            A = Phi[np.ix_(mask, mask)]
            U, sv, Vt = np.linalg.svd(A)
            kvec = Phi[i, mask]
            proj = kvec @ Vt.T
            uy = U.T @ y[mask]
            denom = sv[:, None] ** 2 + lams[None, :]
            filt = np.where(denom > 0, sv[:, None] / denom, 0.0)
            # λ=0 трактуем как численный псевдообратный фильтр (σ > tol)
            tiny = sv < 1e-10 * (sv.max() if sv.size else 1.0)
            if np.any(lams == 0):
                f0 = np.where(tiny, 0.0, 1.0 / np.where(tiny, 1.0, sv))
                filt[:, lams == 0] = f0[:, None]
            preds = (proj * uy) @ filt
            errs[i, :] = y[i] - preds
    rmse = np.sqrt(np.mean(errs**2, axis=0))
    if return_preds:
        return rmse, y[:, None] - errs
    return rmse


def loo_idw(xy: np.ndarray, y: np.ndarray, power: float = 2.0):
    """LOO-CV для обратных взвешенных расстояний (IDW)."""
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1)
    np.fill_diagonal(d2, np.inf)
    w = d2 ** (-power / 2.0)
    w = np.where(np.isinf(w), 0.0, w)
    pred = (w @ y) / w.sum(axis=1)
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    return rmse, pred


def loo_mean(y: np.ndarray) -> float:
    """LOO-ошибка тривиального предиктора (среднее остальных станций)."""
    n = len(y)
    pred = (y.sum() - y) / (n - 1)
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    e = y - pred
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "bias": float(np.mean(e)),
    }


# ---------------------------------------------------------------- размещение


def variance_field(design_xy: np.ndarray, grid_xy: np.ndarray, s: float, lam: float):
    """σ²(x) = k(x,x) - k_xᵀ (K + λI)^-1 k_x на сетке."""
    K = kernel(design_xy, design_xy, s) + lam * np.eye(len(design_xy))
    kxg = kernel(grid_xy, design_xy, s)  # M × n
    c = cho_factor(K, lower=True)
    v = cho_solve(c, kxg.T).T
    var = 1.0 - np.einsum("ij,ij->i", kxg, v)
    return var


def total_variance(design_xy: np.ndarray, grid_xy: np.ndarray, s: float, lam: float) -> float:
    return float(variance_field(design_xy, grid_xy, s, lam).sum())


def total_variance_and_grad(
    stations_xy: np.ndarray,
    new_pts: np.ndarray,
    grid_xy: np.ndarray,
    s: float,
    lam: float,
) -> tuple[float, np.ndarray]:
    """Σσ²(дизайн) и аналитический градиент по координатам новых точек.

    f = M - tr(A^{-1} B Bᵀ), A = K_DD + λI, B = K_DG, W = A^{-1} B,
    S = W Wᵀ. Для новой точки D_i:
      ∂f/∂D_i = (2/s²)[Σ_g W_ig K_ig (D_i - G_g)
                       - Σ_{j≠i} S_ij K_ij (D_i - D_j)].
    """
    pts = np.asarray(new_pts, dtype=float).reshape(-1, 2)
    n0 = len(stations_xy)
    design = np.vstack([stations_xy, pts])
    N = len(design)
    M = len(grid_xy)
    Kdd = kernel(design, design, s)
    A = Kdd + lam * np.eye(N)
    Kdg = kernel(design, grid_xy, s)
    cf = cho_factor(A, lower=True)
    W = cho_solve(cf, Kdg)
    f = float(M - np.sum(Kdg * W))
    S = W @ W.T
    KW = Kdg * W
    sumKW = KW.sum(axis=1)
    weighted_grid = KW @ grid_xy
    term1 = sumKW[:, None] * design - weighted_grid
    SK = S * Kdd
    np.fill_diagonal(SK, 0.0)
    rowsum = SK.sum(axis=1)
    term2 = -(rowsum[:, None] * design - SK @ design)
    grad = (2.0 / (s * s)) * (term1 + term2)
    return f, grad[n0:].ravel()


def greedy_placement(
    stations_xy: np.ndarray,
    candidates_xy: np.ndarray,
    grid_xy: np.ndarray,
    s: float,
    lam: float,
    k_max: int,
    verbose: bool = True,
):
    """Жадный выбор k точек: на каждом шаге минимизируем суммарную дисперсию."""
    design = stations_xy.copy()
    chosen = []
    history = [total_variance(design, grid_xy, s, lam)]
    # кандидаты, не совпадающие с уже выбранными (с точностью до 1e-9)
    avail = candidates_xy.copy()
    for step in range(k_max):
        best_val = np.inf
        best_xy = None
        for j in range(len(avail)):
            trial = np.vstack([design, avail[j]])
            val = total_variance(trial, grid_xy, s, lam)
            if val < best_val:
                best_val = val
                best_xy = avail[j]
        design = np.vstack([design, best_xy])
        chosen.append(best_xy)
        history.append(best_val)
        # убираем выбранную точку из кандидатов
        avail = avail[np.linalg.norm(avail - best_xy, axis=1) > 1e-6]
        if verbose:
            print(f"  greedy step {step + 1}: total var = {best_val:.1f} (снижение {100 * (1 - best_val / history[0]):.1f}%)", flush=True)
    return np.array(chosen), np.array(history)


def refine_placement(
    stations_xy: np.ndarray,
    init_points: np.ndarray,
    grid_xy: np.ndarray,
    s: float,
    lam: float,
    bounds: tuple[tuple[float, float], tuple[float, float]],
):
    """Уточнение координат новых датчиков L-BFGS-B по суммарной дисперсии."""
    from scipy.optimize import minimize

    k = len(init_points)
    x0 = init_points.ravel()

    def obj(z):
        pts = z.reshape(k, 2)
        design = np.vstack([stations_xy, pts])
        return total_variance(design, grid_xy, s, lam)

    xb, yb = bounds
    bnds = [(xb[0], xb[1]), (yb[0], yb[1])] * k
    res = minimize(obj, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 200})
    return res.x.reshape(k, 2), float(res.fun), bool(res.success)
