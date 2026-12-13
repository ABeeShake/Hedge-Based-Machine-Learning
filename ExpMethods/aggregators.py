"""ExpMethods/aggregators.py -- dependency-light online expert aggregators.

This module needs only NumPy, so the same code runs in the SLURM pipeline, in
``analysis/compare_fixed_share.py`` and in the unit tests. ``ExpMethods/simulate.py``
exposes these functions through its usual ``(forecasts, losses, **kwargs)``
interface.

Timing convention (shared with the rest of the code base)
---------------------------------------------------------
``f_mat[t, k]`` is expert k's forecast *for* time t, issued at time t - h.
``l_mat[t, k]`` is its squared error, which becomes known at time t.
At step g the aggregator first learns from ``l_mat[g]`` and then issues the
combined forecast for ``g + h``. No information later than g is used.

One engine, ``run_hedge``, covers the variants below.

=============================  ===========  ============  =========
variant                        update       scale         alpha
=============================  ===========  ============  =========
HBML-SFHDF (results to date)   cumulative   ema           0
Algorithm 1 in the manuscript  recursive    decay_max     1/n^2
=============================  ===========  ============  =========

``update``
    ``cumulative``: w ~ exp(-sum_s loss_s / L_t)  (whole history rescaled by today's L)
    ``recursive`` : v ~ p_t * exp(-(loss_t - min loss_t) / L_t)
``scale``  (L_t, the loss scale; gamma is the forgetting rate)
    ``ema``         : L_t = (1 - gamma) L_{t-1} + gamma * max_k loss_t
    ``decay_max``   : L_t = max((1 - gamma) L_{t-1}, max_k loss_t)
    ``running_max`` : L_t = max(L_{t-1}, max_k loss_t)
``alpha``  (Fixed-Share mixing, p_{t+1} = (1 - a) v' + a / K)
    0 / None  : no sharing
    float     : constant sharing rate
    "d"       : a_n = 1 / (n + 1)        (n = number of updates so far)
    "fd"      : a_n = 1 / (n + 1)^2
"""
import math
import numpy as np

EPS = 1e-8
UPDATES = ("cumulative", "recursive", "ftl")
SCALES = ("ema", "decay_max", "running_max", "sqrt_sum_sq")
LOSS_FUNCTIONS = ("squared", "mae", "huber15", "huber25", "pinball20", "asym_hypo")


def compute_point_loss(pred, target, loss_fn="squared"):
    """Elementwise forecasting loss on real target slots (pred and target broadcast cleanly)."""
    if loss_fn == "squared":
        return (pred - target) ** 2
    if loss_fn == "mae":
        return np.abs(pred - target)
    if loss_fn in ("huber15", "huber25"):
        delta = 15.0 if loss_fn == "huber15" else 25.0
        err = np.abs(pred - target)
        return np.where(err <= delta, 0.5 * err ** 2, delta * (err - 0.5 * delta))
    if loss_fn == "pinball20":
        tau = 0.20
        diff = target - pred
        return np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)
    if loss_fn == "asym_hypo":
        sq = (pred - target) ** 2
        return np.where((target < 80.0) & (pred > target), 4.0 * sq, sq)
    raise ValueError(f"Unknown loss_fn {loss_fn!r}; expected one of {LOSS_FUNCTIONS}")


def _point_loss_deriv(pred, target, loss_fn="squared"):
    """Derivative (or subgradient) d/d(pred) of compute_point_loss(pred, target, loss_fn)."""
    r = pred - target
    if loss_fn == "squared":
        return 2.0 * r
    if loss_fn == "mae":
        return np.sign(r)
    if loss_fn in ("huber15", "huber25"):
        delta = 15.0 if loss_fn == "huber15" else 25.0
        return np.clip(r, -delta, delta)
    if loss_fn == "pinball20":
        tau = 0.20
        return np.where(r >= 0.0, 1.0 - tau, -tau)
    if loss_fn == "asym_hypo":
        w = np.where((target < 80.0) & (r > 0.0), 4.0, 1.0)
        return 2.0 * w * r
    raise ValueError(f"Unknown loss_fn {loss_fn!r}; expected one of {LOSS_FUNCTIONS}")


def scorable(f_mat, targets):
    """Rows with an issued forecast (every expert column non-zero; unissued rows are 0) and a real
    reading (finite target). Only these rows produce feedback or enter any score."""
    f_mat = np.asarray(f_mat, dtype=float)
    if f_mat.ndim == 1:
        f_mat = f_mat[:, None]
    y = np.asarray(targets, dtype=float).ravel()
    n = min(len(f_mat), len(y))
    ok = np.zeros(len(f_mat), dtype=bool)
    f = f_mat[:n]
    ok[:n] = np.isfinite(y[:n]) & np.all(np.isfinite(f) & (f != 0), axis=1)
    return ok


def online_losses(f_mat, targets, start, horizon, loss_fn="squared"):
    """Online feedback losses; zero (= no feedback, aggregators skip the update) on warm-up and
    non-scorable rows. Defaults to squared error, mirroring simulate.get_online_losses."""
    f_mat = np.asarray(f_mat, dtype=float)
    y = np.asarray(targets, dtype=float).reshape(-1, 1)
    with np.errstate(invalid="ignore"):
        l_mat = compute_point_loss(f_mat, y, loss_fn=loss_fn)
    l_mat[: start + horizon] = 0.0
    l_mat[~scorable(f_mat, y)] = 0.0
    return l_mat


def alpha_value(alpha, n):
    """Sharing rate applied after the n-th weight update (n >= 1)."""
    if alpha is None:
        return 0.0
    if isinstance(alpha, str):
        if alpha == "fd":
            return 1.0 / (n + 1) ** 2
        if alpha == "d":
            return 1.0 / (n + 1)
        if alpha in ("0", "none", ""):
            return 0.0
        return float(alpha)
    if callable(alpha):
        return float(alpha(n))
    return float(alpha)


def _alpha_array(alpha, n_act):
    """Vectorized sharing rates for update counts 1..n_act."""
    if alpha is None or alpha == 0.0:
        return None
    if isinstance(alpha, str):
        if alpha in ("0", "none", ""):
            return None
        if alpha == "fd":
            n = np.arange(1, n_act + 1, dtype=float)
            return 1.0 / ((n + 1.0) ** 2)
        if alpha == "d":
            n = np.arange(1, n_act + 1, dtype=float)
            return 1.0 / (n + 1.0)
        val = float(alpha)
        return None if val <= 0.0 else np.full(n_act, val, dtype=float)
    if callable(alpha):
        return np.array([float(alpha(i)) for i in range(1, n_act + 1)], dtype=float)
    val = float(alpha)
    return None if val <= 0.0 else np.full(n_act, val, dtype=float)


def _compute_scale_array(l_top, scale, gamma, lnK):
    """Compute per-active-update loss scale L_t matching scalar run_hedge semantics."""
    if scale == "sqrt_sum_sq":
        return np.sqrt(np.cumsum(l_top * l_top) / lnK)
    if scale == "running_max":
        return np.maximum(EPS, np.maximum.accumulate(l_top))
    n = len(l_top)
    out = np.empty(n, dtype=float)
    L = EPS
    one_m = 1.0 - gamma
    if scale == "ema":
        for i, x in enumerate(l_top.tolist()):
            L = one_m * L + gamma * x
            out[i] = L
    else:  # decay_max
        for i, x in enumerate(l_top.tolist()):
            d = one_m * L
            L = x if x > d else d
            out[i] = L
    return out


def _run_hedge_vectorized(f_mat, l_mat, y, ok, *, start, horizon, update, scale, gamma,
                          alpha, return_weights):
    """Exact vectorized path for cumulative and FTL updates (covers HBML-SFH-Sqrt, SFHDF, FTL)."""
    T, K = l_mat.shape
    lnK = max(float(np.log(max(K, 2))), 1e-12)
    W = np.ones((T + 1, K), dtype=float) / K if return_weights else None
    out_f = np.zeros(T, dtype=float)
    out_l = np.zeros(T, dtype=float)

    if start >= T:
        return (out_f, out_l, W) if return_weights else (out_f, out_l)

    l_slice = l_mat[start:]
    active = np.any(l_slice != 0.0, axis=1)
    act_idx = np.flatnonzero(active)
    n_act = len(act_idx)

    if n_act > 0:
        l_act = l_slice[act_idx]
        nan_mask = np.isnan(l_act)
        has_nan = bool(nan_mask.any())
        if has_nan:
            all_nan = nan_mask.all(axis=1)
            with np.errstate(all="ignore"):
                row_max = np.nanmax(l_act, axis=1)
            row_max = np.where(all_nan, 0.0, row_max)
            l_safe = np.where(nan_mask, row_max[:, None], l_act)
        else:
            l_safe = l_act

        l_top = l_safe.max(axis=1)
        L_eff = np.maximum(_compute_scale_array(l_top, scale, gamma, lnK), EPS)
        cum = np.cumsum(l_safe, axis=0)

        if update == "ftl":
            c_masked = np.where(nan_mask, np.inf, cum) if has_nan else cum
            best_val = c_masked.min(axis=1, keepdims=True)
            leaders = np.isclose(c_masked, best_val, rtol=1e-12, atol=1e-12)
            v = leaders.astype(float) / np.maximum(leaders.sum(axis=1, keepdims=True), 1)
        else:
            log_w = -cum / L_eff[:, None]
            if has_nan:
                log_w = np.where(nan_mask, -np.inf, log_w)
            finite = np.isfinite(log_w)
            row_has_fin = finite.any(axis=1)
            lw_max = np.where(finite, log_w, -np.inf).max(axis=1)
            lw_max = np.where(row_has_fin, lw_max, 0.0)[:, None]
            with np.errstate(invalid="ignore"):
                v = np.where(finite, np.exp(np.where(finite, log_w - lw_max, -np.inf)), 0.0)
            s = v.sum(axis=1, keepdims=True)
            good = row_has_fin[:, None] & (s > 1e-12)
            v = np.where(good, v / np.where(good, s, 1.0), 1.0 / K)

        a_arr = _alpha_array(alpha, n_act)
        if a_arr is not None:
            a_col = a_arr[:, None]
            w_act = np.where(a_col > 0.0, (1.0 - a_col) * v + a_col / K, v)
        else:
            w_act = v

        w_table = np.empty((n_act + 1, K), dtype=float)
        w_table[0] = 1.0 / K
        w_table[1:] = w_act
        step_idx = np.cumsum(active)
        w_all = w_table[step_idx]
    else:
        w_all = np.full((T - start, K), 1.0 / K, dtype=float)

    if return_weights:
        W[start + 1:] = w_all

    t0 = start + horizon
    if t0 < T:
        m = T - t0
        w_pred = w_all[:m]
        pred = np.nansum(w_pred * f_mat[t0:T], axis=1)
        out_f[t0:T] = pred
        if y is not None:
            y_end = min(T, len(y))
            if y_end > t0:
                ny = y_end - t0
                sq = (pred[:ny] - y[t0:y_end]) ** 2
                out_l[t0:y_end] = np.where(ok[t0:y_end], sq, np.nan)
            if y_end < T:
                ny = max(0, y_end - t0)
                out_l[max(t0, y_end):T] = np.nansum(w_pred[ny:] * l_mat[max(t0, y_end):T], axis=1)
        else:
            out_l[t0:T] = np.nansum(w_pred * l_mat[t0:T], axis=1)

    return (out_f, out_l, W) if return_weights else (out_f, out_l)


def run_hedge(f_mat, l_mat, targets=None, *, start, horizon, update="cumulative",
              scale="ema", gamma=0.2, alpha=0.0, return_weights=False):
    """Run one aggregator over a single participant.

    Returns ``(forecasts, losses)`` or ``(forecasts, losses, weights)`` where
    ``weights[g + 1]`` is the distribution in force after step g.
    """
    if update not in UPDATES:
        raise ValueError(f"update must be one of {UPDATES}")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}")
    f_mat = np.asarray(f_mat, dtype=float)
    l_mat = np.asarray(l_mat, dtype=float)
    T, K = l_mat.shape
    y = None if targets is None else np.asarray(targets, dtype=float).ravel()
    gamma = float(gamma)
    ok = scorable(f_mat, y) if y is not None else np.ones(T, dtype=bool)

    if update in ("cumulative", "ftl"):
        return _run_hedge_vectorized(
            f_mat, l_mat, y, ok, start=start, horizon=horizon, update=update,
            scale=scale, gamma=gamma, alpha=alpha, return_weights=return_weights,
        )

    # Lean scalar loop for recursive updates (HBML-FS / Rec-NoShare)
    L = EPS
    sum_sq = 0.0
    lnK = max(math.log(max(K, 2)), 1e-12)
    invK = 1.0 / K
    w = [invK] * K
    W = np.ones((T + 1, K), dtype=float) / K if return_weights else None
    out_f = np.zeros(T, dtype=float)
    out_l = np.zeros(T, dtype=float)
    n_upd = 0

    f_rows = f_mat.tolist()
    l_rows = l_mat.tolist()
    y_list = None if y is None else y.tolist()
    y_len = 0 if y_list is None else len(y_list)
    ok_list = ok.tolist()
    one_m_g = 1.0 - gamma
    _exp = math.exp
    _log = math.log
    _isnan = math.isnan
    _isfinite = math.isfinite

    alpha_kind = 0  # 0=none/zero, 1=const, 2=d, 3=fd, 4=callable
    alpha_const = 0.0
    if alpha is not None:
        if isinstance(alpha, str):
            if alpha == "fd":
                alpha_kind = 3
            elif alpha == "d":
                alpha_kind = 2
            elif alpha not in ("0", "none", ""):
                alpha_const = float(alpha)
                alpha_kind = 1 if alpha_const > 0.0 else 0
        elif callable(alpha):
            alpha_kind = 4
        else:
            alpha_const = float(alpha)
            alpha_kind = 1 if alpha_const > 0.0 else 0

    for g in range(start, T):
        row_l = l_rows[g]
        any_nz = False
        for k in range(K):
            if row_l[k] != 0.0:
                any_nz = True
                break
        if any_nz:
            has_nan = False
            l_max = -math.inf
            for k in range(K):
                lk = row_l[k]
                if _isnan(lk):
                    has_nan = True
                elif lk > l_max:
                    l_max = lk
            if has_nan:
                fill = 0.0 if l_max == -math.inf else l_max
                l_safe = [fill if _isnan(lk) else lk for lk in row_l]
                l_top = max(l_safe)
            else:
                l_safe = row_l
                l_top = l_max

            if scale == "ema":
                L = one_m_g * L + gamma * l_top
            elif scale == "decay_max":
                d = one_m_g * L
                L = l_top if l_top > d else d
            elif scale == "sqrt_sum_sq":
                sum_sq += l_top * l_top
                L = math.sqrt(sum_sq / lnK)
            else:
                if l_top > L:
                    L = l_top
            L_eff = L if L > EPS else EPS
            inv_L = 1.0 / L_eff

            l_min = min(l_safe)
            log_w = [0.0] * K
            max_lw = -math.inf
            has_fin = False
            for k in range(K):
                if has_nan and _isnan(row_l[k]):
                    log_w[k] = -math.inf
                    continue
                wk = w[k]
                lw = (-math.inf) if wk <= 0.0 else (_log(wk) - (l_safe[k] - l_min) * inv_L)
                log_w[k] = lw
                if _isfinite(lw):
                    has_fin = True
                    if lw > max_lw:
                        max_lw = lw

            if has_fin:
                v = [0.0] * K
                s = 0.0
                for k in range(K):
                    lw = log_w[k]
                    if _isfinite(lw):
                        ek = _exp(lw - max_lw)
                        v[k] = ek
                        s += ek
                if s > 1e-12:
                    inv_s = 1.0 / s
                    v = [vk * inv_s for vk in v]
                else:
                    v = [invK] * K
            else:
                v = [invK] * K

            n_upd += 1
            if alpha_kind == 0:
                w = v
            else:
                if alpha_kind == 1:
                    a = alpha_const
                elif alpha_kind == 2:
                    a = 1.0 / (n_upd + 1)
                elif alpha_kind == 3:
                    np1 = n_upd + 1
                    a = 1.0 / (np1 * np1)
                else:
                    a = float(alpha(n_upd))
                if a > 0.0:
                    one_m_a = 1.0 - a
                    a_k = a * invK
                    w = [one_m_a * vk + a_k for vk in v]
                else:
                    w = v

        if return_weights:
            W[g + 1] = w
        t_target = g + horizon
        if t_target < T:
            fr = f_rows[t_target]
            pred = 0.0
            for k in range(K):
                fk = fr[k]
                if not _isnan(fk):
                    pred += w[k] * fk
            out_f[t_target] = pred
            if y_list is not None and t_target < y_len:
                if ok_list[t_target]:
                    diff = pred - y_list[t_target]
                    out_l[t_target] = diff * diff
                else:
                    out_l[t_target] = math.nan
            else:
                lr = l_rows[t_target]
                lsum = 0.0
                for k in range(K):
                    lk = lr[k]
                    if not _isnan(lk):
                        lsum += w[k] * lk
                out_l[t_target] = lsum

    if return_weights:
        return out_f, out_l, W
    return out_f, out_l


# Named configurations. PRIMARY_SPECS keys are the model names written to disk.
SPECS = {
    "HBML-SFHDF": dict(update="cumulative", scale="ema", gamma=0.2, alpha=0.0),
    "HBML-FS": dict(update="recursive", scale="decay_max", gamma=0.2, alpha="fd"),
    "HBML-SFH-Sqrt": dict(update="cumulative", scale="sqrt_sum_sq", gamma=0.0, alpha=0.0),
    "FTL": dict(update="ftl", scale="running_max", gamma=0.0, alpha=0.0),
}


def run_named(name, f_mat, l_mat, targets=None, **kwargs):
    """Run the aggregator registered as ``name`` in SPECS; ``start`` and ``horizon`` are required keywords.

    ``gamma``, ``alpha``, ``update`` and ``scale`` override the registered spec; see ``run_hedge`` for the return value."""
    spec = dict(SPECS[name])
    spec.update({k: v for k, v in kwargs.items() if k in ("gamma", "alpha", "update", "scale")})
    return run_hedge(f_mat, l_mat, targets, start=kwargs["start"], horizon=kwargs["horizon"],
                     return_weights=kwargs.get("return_weights", False), **spec)


def _run_interleaved(runner_fn, f_mat, l_mat, targets, *, start, horizon, return_weights=False):
    """Shared (horizon + 1) modulo-strided non-delayed interleaved wrapper."""
    f_mat = np.asarray(f_mat, dtype=float)
    l_mat = np.asarray(l_mat, dtype=float)
    y = None if targets is None else np.asarray(targets, dtype=float).ravel()
    T, K = f_mat.shape
    stride = int(horizon) + 1
    out_f = np.zeros(T, dtype=float)
    ok = scorable(f_mat, y) if y is not None else np.ones(T, dtype=bool)
    out_l = np.zeros(T, dtype=float)
    out_l[int(start) + int(horizon):] = np.nan
    W = np.ones((T + 1, K), dtype=float) / K if return_weights else None

    for r in range(stride):
        idx_r = np.arange(int(start) + int(horizon) + r, T, stride)
        if len(idx_r) == 0:
            continue
        f_pad = np.vstack([np.zeros((1, K), dtype=float), f_mat[idx_r]])
        l_pad = np.vstack([np.zeros((1, K), dtype=float), l_mat[idx_r]])
        y_pad = np.r_[np.nan, y[idx_r]] if y is not None else None
        res = runner_fn(f_pad, l_pad, y_pad)
        if return_weights:
            f_sub, l_sub, w_sub = res
            W[idx_r + 1] = w_sub[1:len(idx_r) + 1]
        else:
            f_sub, l_sub = res
        out_f[idx_r] = f_sub[1:]
        if y is not None:
            valid = ok[idx_r]
            out_l[idx_r[valid]] = l_sub[1:][valid]
        else:
            out_l[idx_r] = l_sub[1:]

    if return_weights:
        return out_f, out_l, W
    return out_f, out_l


def run_interleaved_hedge(name, f_mat, l_mat, targets, *, start, horizon, return_weights=False, **kwargs):
    """Run (horizon + 1) independent interleaved non-delayed Hedge learners across slot offsets."""
    return _run_interleaved(
        lambda f_sub, l_sub, y_sub: run_named(name, f_sub, l_sub, y_sub, start=0, horizon=1,
                                              return_weights=return_weights, **kwargs),
        f_mat, l_mat, targets, start=start, horizon=horizon, return_weights=return_weights,
    )


def run_mixture_eg(f_mat, l_mat, targets, *, start, horizon, loss_fn="squared",
                   prior_mix=0.0, return_weights=False):
    """Scale-free Exponentiated Gradient optimizing ensemble mixture loss l(w^T f_t, y_t) directly.

    Uses causal delayed gradient feedback g_t = d/dw l(w^T f_t, y_t) = psi'(pred_retro - y_t) * f_t,
    normalized via Orabona-Pal adaptive range scale L_t = sqrt(sum_s (max g_s - min g_s)^2 / ln K).
    Because predictions are shifted around pred_retro, the rule is both shift- and unit-scale invariant.
    Returns squared error in ``out_l`` for uniform RMSE evaluation alongside online predictions.
    """
    f_mat = np.asarray(f_mat, dtype=float)
    y = np.asarray(targets, dtype=float).ravel()
    T, K = f_mat.shape
    lnK = max(math.log(max(K, 2)), 1e-12)
    invK = 1.0 / K
    w = [invK] * K
    cum_g = [0.0] * K
    sum_sq = 0.0
    W = np.ones((T + 1, K), dtype=float) / K if return_weights else None
    out_f = np.zeros(T, dtype=float)
    out_l = np.zeros(T, dtype=float)
    ok = scorable(f_mat, y)

    f_rows = f_mat.tolist()
    y_list = y.tolist()
    y_len = len(y_list)
    ok_list = ok.tolist()
    g_start_upd = start + horizon
    _isfinite = math.isfinite
    _isnan = math.isnan
    _exp = math.exp
    _sqrt = math.sqrt
    if loss_fn not in LOSS_FUNCTIONS:
        raise ValueError(f"Unknown loss_fn {loss_fn!r}; expected one of {LOSS_FUNCTIONS}")

    for g in range(start, T):
        if g >= g_start_upd and g < y_len and ok_list[g]:
            fg = f_rows[g]
            fin_cnt = 0
            ws = 0.0
            for k in range(K):
                if _isfinite(fg[k]):
                    fin_cnt += 1
                    ws += w[k]
            if fin_cnt > 0:
                pred_retro = 0.0
                if ws > 1e-12:
                    inv_ws = 1.0 / ws
                    for k in range(K):
                        fk = fg[k]
                        if _isfinite(fk):
                            pred_retro += (w[k] * inv_ws) * fk
                else:
                    inv_fc = 1.0 / fin_cnt
                    for k in range(K):
                        fk = fg[k]
                        if _isfinite(fk):
                            pred_retro += inv_fc * fk
                r = pred_retro - y_list[g]
                if loss_fn == "squared":
                    d_loss = 2.0 * r
                elif loss_fn == "mae":
                    d_loss = 1.0 if r > 0.0 else (-1.0 if r < 0.0 else 0.0)
                elif loss_fn == "huber15":
                    d_loss = 15.0 if r > 15.0 else (-15.0 if r < -15.0 else r)
                elif loss_fn == "huber25":
                    d_loss = 25.0 if r > 25.0 else (-25.0 if r < -25.0 else r)
                elif loss_fn == "pinball20":
                    d_loss = 0.80 if r >= 0.0 else -0.20
                else:  # asym_hypo
                    d_loss = (8.0 if (y_list[g] < 80.0 and r > 0.0) else 2.0) * r

                g_min = math.inf
                g_max = -math.inf
                grads = [0.0] * K
                for k in range(K):
                    fk = fg[k]
                    gk = d_loss * (fk - pred_retro) if _isfinite(fk) else 0.0
                    grads[k] = gk
                    if gk < g_min:
                        g_min = gk
                    if gk > g_max:
                        g_max = gk
                osc = g_max - g_min
                sum_sq += osc * osc
                L_val = _sqrt(sum_sq / lnK)
                inv_L = 1.0 / (L_val if L_val > EPS else EPS)

                max_lw = -math.inf
                log_w = [-math.inf] * K
                for k in range(K):
                    cum_g[k] += grads[k]
                    if _isfinite(fg[k]):
                        lw = -cum_g[k] * inv_L
                        log_w[k] = lw
                        if lw > max_lw:
                            max_lw = lw

                v = [0.0] * K
                s = 0.0
                for k in range(K):
                    lw = log_w[k]
                    if lw != -math.inf:
                        ek = _exp(lw - max_lw)
                        v[k] = ek
                        s += ek
                if s > 1e-12:
                    inv_s = 1.0 / s
                    v = [vk * inv_s for vk in v]
                else:
                    inv_fc = 1.0 / fin_cnt
                    v = [inv_fc if _isfinite(fg[k]) else 0.0 for k in range(K)]
                if prior_mix > 0.0:
                    one_m = 1.0 - prior_mix
                    pm_k = prior_mix * invK
                    w = [one_m * vk + pm_k for vk in v]
                else:
                    w = v

        if return_weights:
            W[g + 1] = w
        t_target = g + horizon
        if t_target < T:
            fr = f_rows[t_target]
            pred = 0.0
            for k in range(K):
                fk = fr[k]
                if not _isnan(fk):
                    pred += w[k] * fk
            out_f[t_target] = pred
            if t_target < y_len:
                if ok_list[t_target]:
                    diff = pred - y_list[t_target]
                    out_l[t_target] = diff * diff
                else:
                    out_l[t_target] = math.nan

    if return_weights:
        return out_f, out_l, W
    return out_f, out_l


def run_interleaved_mixture_eg(f_mat, l_mat, targets, *, start, horizon, loss_fn="squared",
                               prior_mix=0.0, return_weights=False):
    """Run (horizon + 1) independent interleaved sub-learners of ``run_mixture_eg``."""
    return _run_interleaved(
        lambda f_sub, l_sub, y_sub: run_mixture_eg(
            f_sub, l_sub, y_sub, start=0, horizon=1, loss_fn=loss_fn,
            prior_mix=prior_mix, return_weights=return_weights,
        ),
        f_mat, l_mat, targets, start=start, horizon=horizon, return_weights=return_weights,
    )
