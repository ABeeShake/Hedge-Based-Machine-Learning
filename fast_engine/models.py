"""fast_engine/models.py -- online experts for the walk-forward simulation (engine v2).

Common protocol (see ``BaseExpert``)
-----------------------------------
``forecast(history, valid)`` receives the grid inputs up to the origin, ``y[0..t]`` (5-min slots;
short gaps filled, long gaps bridged; see ExpMethods/timegrid.py) and the mask of slots outside long
gaps, the mask of slots holding a real reading, and returns the forecast of ``y[t+h]``. Training
windows lie outside long gaps, and every training target is a real reading: the h-step end point
must be observed and trajectory losses are masked to observed slots, so short-gap fills are used
only as inputs. Experts with parameters are (re)fitted on ``y[0..t]`` the first time
they are called (the end of the burn-in) and again every ``retrain_interval`` steps; between
refits they only condition on new data. Nothing after ``t`` is ever used.

``context_len`` (None = full history) is the look-back window an expert conditions on:
ARIMA/ETS are fitted to it and N-HITS uses it as its input length. Learned experts (NODE,
N-HITS, XGBoost) are trained on all readings observed up to the refit time.

Heavy dependencies (torch, xgboost, statsforecast, neuralforecast) are imported lazily so
the cheap experts and the tests run without them.
"""
import os
import time
from typing import Optional

import numpy as np

from ExpMethods.globals import Seeds

from . import features as ft


EXPERT_LOSSES = ("mse", "huber20", "pinball20", "asym_hypo")


def resolve_device(device=None):
    import torch
    if device is not None:
        return device
    if os.environ.get("FAST_ENGINE_DEVICE", "cpu").strip().lower() == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BaseExpert:
    name = "base"
    needs_fit = True

    def __init__(self, horizon, context_len=None, retrain_interval=288, seed=Seeds.ENGINE, expert_loss="mse"):
        if expert_loss not in EXPERT_LOSSES:
            raise ValueError(f"expert_loss must be one of {EXPERT_LOSSES}, got {expert_loss!r}")
        self.horizon = int(horizon)
        self.context_len = None if (context_len is None or context_len <= 0) else int(context_len)
        self.retrain_interval = int(retrain_interval)
        self.seed = seed
        self.expert_loss = str(expert_loss)
        self.last_fit_t = None
        self.fit_seconds = []
        self.valid = None
        self.observed = None
        self.fit_log = []    # one dict per refit: window counts and whether early stopping ran

    def lookback(self, history):
        return history if self.context_len is None else history[-self.context_len:]

    def fit(self, history):  # pragma: no cover - overridden
        raise NotImplementedError

    def predict(self, history):  # pragma: no cover - overridden
        raise NotImplementedError

    def forecast(self, history, valid=None, observed=None):
        if not (isinstance(history, np.ndarray) and history.ndim == 1 and history.dtype == np.float64):
            history = np.asarray(history, dtype=float).ravel()
        n = len(history)
        if valid is None:
            self.valid = None
        elif isinstance(valid, np.ndarray) and valid.dtype == np.bool_ and valid.ndim == 1:
            self.valid = valid[:n]
        else:
            self.valid = np.asarray(valid, dtype=bool)[:n]
        if observed is None:
            self.observed = None
        elif isinstance(observed, np.ndarray) and observed.dtype == np.bool_ and observed.ndim == 1:
            self.observed = observed[:n]
        else:
            self.observed = np.asarray(observed, dtype=bool)[:n]
        t = n - 1
        if self.needs_fit and (self.last_fit_t is None or t - self.last_fit_t >= self.retrain_interval):
            t0 = time.perf_counter()
            self.fit(history)
            self.fit_seconds.append(time.perf_counter() - t0)
            self.last_fit_t = t
        return float(self.predict(history))


class Persistence(BaseExpert):
    """y_hat(t+h) = y(t)."""
    name = "Persistence"
    needs_fit = False

    def predict(self, history):
        return history[-1]


class RunningMean(BaseExpert):
    """y_hat(t+h) = mean of the real readings in y(0..t) (ignores context_len and gap fills)."""
    name = "RunningMean"
    needs_fit = False

    def __init__(self, **kw):
        super().__init__(**kw)
        self._rm_n = 0
        self._rm_sum = 0.0
        self._rm_cnt = 0
        self._rm_first = None

    def predict(self, history):
        n = len(history)
        mask = self.observed if self.observed is not None else self.valid
        if mask is None:
            return history.mean()
        # Incremental O(1) update when advancing monotonically along the same series
        if self._rm_n > 0 and n >= self._rm_n and history[0] == self._rm_first:
            if n > self._rm_n:
                seg_m = mask[self._rm_n:n]
                if seg_m.any():
                    self._rm_sum += float(history[self._rm_n:n][seg_m].sum())
                    self._rm_cnt += int(seg_m.sum())
                self._rm_n = n
        else:
            self._rm_first = float(history[0]) if n else None
            self._rm_n = n
            if mask.any():
                self._rm_sum = float(history[mask].sum())
                self._rm_cnt = int(mask.sum())
            else:
                self._rm_sum = 0.0
                self._rm_cnt = 0
        return (self._rm_sum / self._rm_cnt) if self._rm_cnt > 0 else history.mean()


class StatsForecaster(BaseExpert):
    """AutoARIMA / AutoETS: model selection on the look-back window at each refit,
    Kalman-filter state update on the current look-back window at every step."""

    def __init__(self, model_type="arima", **kw):
        super().__init__(**kw)
        self.model_type = model_type.lower()
        self.name = "ARIMA" if self.model_type == "arima" else "ETS"
        self.state = None
        self._fwd_fn = None
        self._fc_fn = None

    def _auto(self):
        from statsforecast.models import AutoARIMA, AutoETS
        return AutoARIMA() if self.model_type == "arima" else AutoETS()

    def fit(self, history):
        m = self._auto()
        m.fit(y=self.lookback(history))
        self.state = m.model_

    def predict(self, history):
        if self._fwd_fn is None:
            from statsforecast.models import forward_arima, forward_ets, forecast_arima, forecast_ets
            if self.model_type == "arima":
                self._fwd_fn, self._fc_fn = forward_arima, forecast_arima
            else:
                self._fwd_fn, self._fc_fn = forward_ets, forecast_ets
        y = self.lookback(history)
        try:
            state = self._fwd_fn(self.state, y)
        except Exception:
            self.fit(history)          # numerical failure: refit on the current window
            state = self.state
        return self._fc_fn(state, h=self.horizon)["mean"][-1]


def _xgb_custom_obj(expert_loss, base_train):
    """Return custom (grad, hess) XGBoost objective for alternative losses, or None for native."""
    if expert_loss in ("mse", "huber20"):
        return None
    base_arr = np.asarray(base_train, dtype=float)
    if expert_loss == "pinball20":
        tau, kappa = 0.20, 2.0
        def obj(preds, dtrain):
            err = preds - dtrain.get_label()
            inside = np.abs(err) <= kappa
            w = np.where(err >= 0.0, 1.0 - tau, tau)
            grad = np.where(inside, (w / kappa) * err, np.where(err > 0.0, 1.0 - tau, -tau))
            hess = np.where(inside, w / kappa, 1e-2)
            return grad, hess
        return obj
    if expert_loss == "asym_hypo":
        def obj(preds, dtrain):
            label = dtrain.get_label()
            err = preds - label
            target_mgdl = base_arr + label
            w = np.where((target_mgdl < 80.0) & (err > 0.0), 4.0, 1.0)
            return 2.0 * w * err, 2.0 * w
        return obj
    raise ValueError(f"Unsupported XGBoost expert_loss={expert_loss!r}")


class XGBoostExpert(BaseExpert):
    """Direct h-step gradient-boosted trees on lagged levels, deltas and rolling statistics
    (fast_engine.features.xgb_features); predicts the change y(t+h) - y(t)."""
    name = "XGBoost"

    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=4, **kw):
        super().__init__(**kw)
        self.n_estimators = n_estimators
        obj_name = "reg:pseudohubererror" if self.expert_loss == "huber20" else "reg:squarederror"
        self.params = {"max_depth": max_depth, "eta": learning_rate, "objective": obj_name,
                       "tree_method": "hist", "subsample": 0.8, "colsample_bytree": 0.8,
                       "lambda": 1.0, "alpha": 0.0, "verbosity": 0, "nthread": 1, "seed": self.seed}
        if self.expert_loss == "huber20":
            self.params["huber_slope"] = 20.0
        self.booster = None

    def fit(self, history):
        import xgboost as xgb
        ends = ft.eligible_ends(self.valid, len(history) - 1, self.horizon, observed=self.observed)
        if len(ends) == 0:
            X, Y = None, None
        else:
            X = ft.xgb_features(history, ends)
            Y = history[ends + self.horizon] - history[ends]
        self.fit_log.append(dict(t=len(history) - 1, n_train=0 if X is None else len(X), n_val=0,
                                 early_stopping=False))
        if X is None or len(X) < 20:
            self.booster = None
        else:
            cust_obj = _xgb_custom_obj(self.expert_loss, history[ends])
            train_kw = {"obj": cust_obj} if cust_obj is not None else {}
            self.booster = xgb.train(
                self.params, xgb.DMatrix(X, label=Y), num_boost_round=self.n_estimators, **train_kw)

    def predict(self, history):
        if self.booster is None:
            return history[-1]
        x = ft.xgb_features_single(history, len(history) - 1)
        return history[-1] + float(self.booster.inplace_predict(x)[0])


def chronological_val_split(pool, horizon, min_train=16, min_val=5):
    """Split sorted eligible end indices into chronological train and held-out validation pools.

    The last 20% of windows (at least `min_val`) are held out. Training windows are restricted to
    ends whose whole target path finishes strictly before the first validation origin
    (e + horizon < val_ends[0]), so no training target overlaps a validation window. If fewer than
    `min_train` such windows exist, no validation set is returned and the caller trains for a
    short fixed budget without early stopping; targets are never allowed to overlap.
    """
    pool = np.asarray(pool, dtype=int)
    empty = np.zeros(0, dtype=int)
    if len(pool) < min_train + min_val:
        return pool, empty
    n_val = max(min_val, len(pool) // 5)
    val_ends = pool[-n_val:]
    strict_train = pool[pool + horizon < val_ends[0]]
    if len(strict_train) < min_train:
        return pool, empty
    return strict_train, val_ends


def _masked_mse(torch, pred, target, mask):
    """Mean squared error over observed target slots only."""
    m = mask.to(pred.dtype)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)


def _masked_expert_loss(torch, pred, target, mask, expert_loss="mse", scale_mgdl=1.0,
                        target_mgdl=None, pred_mgdl=None):
    """Unified masked trajectory loss for NODE and N-HITS across EXPERT_LOSSES."""
    if expert_loss == "mse":
        return _masked_mse(torch, pred, target, mask)
    m = mask.to(pred.dtype)
    r = pred - target
    if expert_loss == "huber20":
        delta = 20.0 / max(float(scale_mgdl), 1e-6)
        abs_r = torch.abs(r)
        elem = torch.where(abs_r <= delta, 0.5 * abs_r ** 2, delta * (abs_r - 0.5 * delta))
    elif expert_loss == "pinball20":
        tau = 0.20
        kappa = 2.0 / max(float(scale_mgdl), 1e-6)
        abs_r = torch.abs(r)
        w = torch.where(r >= 0.0, 1.0 - tau, tau)
        elem = torch.where(abs_r <= kappa, 0.5 * (w / kappa) * r ** 2, w * (abs_r - 0.5 * kappa))
    elif expert_loss == "asym_hypo":
        w = torch.where((target_mgdl < 80.0) & (pred_mgdl > target_mgdl), 4.0, 1.0)
        elem = w * (r ** 2)
    else:
        raise ValueError(f"Unsupported neural expert_loss={expert_loss!r}")
    return (elem * m).sum() / m.sum().clamp_min(1.0)


def _fit_early_stopping(torch, net, opt, n_steps, val_loss_fn, step_fn,
                        eval_every=20, patience=4, max_grad_norm=1.0):
    """Run up to `n_steps` gradient updates with clipping and validation early stopping."""
    has_val = val_loss_fn is not None
    if has_val:
        net.eval()
        with torch.no_grad():
            best_val = float(val_loss_fn())
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        stale = 0
    net.train()
    step = 0
    for step in range(1, n_steps + 1):
        loss = step_fn()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
        opt.step()
        if has_val and (step % eval_every == 0 or step == n_steps):
            net.eval()
            with torch.no_grad():
                v = float(val_loss_fn())
            if np.isfinite(v) and v < best_val * (1.0 - 1e-4):
                best_val = v
                best_state = {k: val.detach().cpu().clone() for k, val in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
            net.train()
    if has_val:
        net.load_state_dict({k: v.to(next(net.parameters()).device) for k, v in best_state.items()})
    net.eval()
    return step


def _build_node_net(torch, hidden_dim, horizon, solver="dopri5", sensitivity="autograd"):
    """Lightweight Neural ODE network (inlined from legacy ExpMethods.models.NODE)."""
    import torch.nn as nn
    from torchdyn.core import NeuralODE
    from torchdyn.nn import DepthCat

    class _NODE(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.horizon = horizon
            f = nn.Sequential(
                DepthCat(1),
                nn.Linear(2, hidden_dim),
                nn.Tanh(),
                DepthCat(1),
                nn.Linear(hidden_dim + 1, 1),
            )
            self.model = NeuralODE(f, sensitivity=sensitivity, solver=solver)
            self.t_span = torch.linspace(0, horizon, horizon + 1)

        def forward(self, x, *args):
            t_eval = args[0] if args else self.t_span
            if x.ndim == 1:
                x = x.unsqueeze(0)
            elif x.ndim == 3:
                x = x[:, 0, :]
            return self.model(x, t_eval)

    return _NODE()


class NODEExpert(BaseExpert):
    """Neural ODE on standardised glucose integrated over normalized unit interval [0, 1].
    Each refit runs up to `fit_steps` Adam steps (first fit: `first_fit_steps`) on mini-batches of
    h-step trajectories with gradient clipping and early stopping on a chronological 20% validation
    split, warm-starting from the previous best checkpoint."""
    name = "NODE"

    def __init__(self, hidden_dim=64, lr=1e-3, weight_decay=1e-3, batch_size=32,
                 first_fit_steps=300, fit_steps=100, device=None, **kw):
        super().__init__(**kw)
        import torch
        torch.manual_seed(self.seed)
        self.torch = torch
        self.device = resolve_device(device)
        # Direct autograd backprop is far faster than adjoint for this small 2-layer field.
        self.net = _build_node_net(torch, hidden_dim=hidden_dim, horizon=self.horizon,
                                   solver="dopri5", sensitivity="autograd").to(self.device)
        # Integrate over normalized tau in [0, 1] so DepthCat time injection remains O(1) across h in {6, 24, 60}.
        self.t_span = torch.linspace(0.0, 1.0, self.horizon + 1, device=self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size, self.first_fit_steps, self.fit_steps = batch_size, first_fit_steps, fit_steps
        self.rng = np.random.default_rng(self.seed)
        self.mu, self.sd = 0.0, 1.0

    def _traj_loss(self, z, ends, offs, obs_t=None):
        torch = self.torch
        s = torch.as_tensor(ends, dtype=torch.long, device=self.device)
        x0 = z[s].unsqueeze(-1)
        idx = s[:, None] + offs
        target = z[idx]
        if obs_t is not None:
            mask = obs_t[idx]
        else:
            mask = torch.as_tensor(ft.target_mask(self.observed, ends, self.horizon), device=self.device)
        traj = self.net(x0, self.t_span)[1]
        pred = traj[1:, :, 0].T
        if self.expert_loss == "mse":
            return _masked_mse(torch, pred, target, mask)
        return _masked_expert_loss(
            torch, pred, target, mask, expert_loss=self.expert_loss, scale_mgdl=self.sd,
            target_mgdl=self.mu + target * self.sd, pred_mgdl=self.mu + pred * self.sd,
        )

    def fit(self, history):
        torch = self.torch
        t, h = len(history) - 1, self.horizon
        pool = ft.eligible_ends(self.valid, t, h, need_path=True, observed=self.observed)
        if len(pool) == 0:
            self.fit_log.append(dict(t=t, n_train=0, n_val=0, early_stopping=False, steps=0))
            return
        train_ends, val_ends = chronological_val_split(pool, h)
        mask = self.observed if self.observed is not None else self.valid
        ref = history if mask is None else history[mask]
        self.mu, self.sd = float(ref.mean()), float(max(ref.std(), 1.0))
        z = torch.tensor((history - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        obs_t = None if self.observed is None else torch.as_tensor(self.observed, dtype=torch.bool, device=self.device)
        n_steps = self.first_fit_steps if not self.fit_seconds else self.fit_steps
        if len(val_ends) == 0:
            n_steps = min(n_steps, 50)
        offs = torch.arange(1, h + 1, device=self.device)
        val_sub = val_ends if len(val_ends) <= 256 else val_ends[-256:]
        val_fn = (lambda: float(self._traj_loss(z, val_sub, offs, obs_t=obs_t))) if len(val_ends) > 0 else None
        step_fn = lambda: self._traj_loss(z, self.rng.choice(train_ends, self.batch_size), offs, obs_t=obs_t)
        steps = _fit_early_stopping(torch, self.net, self.opt, n_steps, val_fn, step_fn)
        self.fit_log.append(dict(t=t, n_train=len(train_ends), n_val=len(val_ends),
                                 early_stopping=len(val_ends) > 0, steps=steps))

    def predict(self, history):
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor([[(history[-1] - self.mu) / self.sd]], dtype=torch.float32, device=self.device)
            return float(self.net(x, self.t_span)[1][-1, 0, 0]) * self.sd + self.mu


class NHITSExpert(BaseExpert):
    """N-HITS (NeuralForecast module) trained with Adam (coupled L2 weight decay), gradient clipping, and
    early stopping on the chronologically held-out final 20% of observed windows up to slot t.
    Warm-started at each refit. Input length = context_len (120 steps for full history)."""
    name = "NHITS"

    def __init__(self, mlp_width=64, lr=5e-4, weight_decay=1e-3, batch_size=64,
                 first_fit_steps=400, fit_steps=120, device=None, **kw):
        super().__init__(**kw)
        import torch
        from neuralforecast.models import NHITS
        torch.manual_seed(self.seed)
        self.torch = torch
        self.device = resolve_device(device)
        self.input_size = self.context_len or 120
        self.net = NHITS(h=self.horizon, input_size=self.input_size, max_steps=1,
                         mlp_units=3 * [[mlp_width, mlp_width]]).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.batch_size, self.first_fit_steps, self.fit_steps = batch_size, first_fit_steps, fit_steps
        self.rng = np.random.default_rng(self.seed)

    def _run(self, Xn, ones_mask=None):
        torch = self.torch
        if isinstance(Xn, torch.Tensor):
            x = Xn if Xn.ndim == 3 else Xn.unsqueeze(-1)
        else:
            x = torch.as_tensor(Xn, dtype=torch.float32, device=self.device).unsqueeze(-1)
        imask = ones_mask if ones_mask is not None else torch.ones_like(x)
        batch = {"insample_y": x, "insample_mask": imask,
                 "futr_exog": None, "hist_exog": None, "stat_exog": None}
        out = self.net(batch)
        return out.reshape(out.shape[0], self.horizon, -1)[:, :, 0]                     # (B, h)

    def fit(self, history):
        torch = self.torch
        t, h = len(history) - 1, self.horizon
        pool = ft.eligible_ends(self.valid, t, h, need_path=True, observed=self.observed)
        if len(pool) == 0:
            self.fit_log.append(dict(t=t, n_train=0, n_val=0, early_stopping=False, steps=0))
            return
        train_ends, val_ends = chronological_val_split(pool, h)
        n_steps = self.first_fit_steps if not self.fit_seconds else self.fit_steps

        # Pre-tensorize series and masks once per fit to eliminate per-step NumPy->Torch transfers
        y_t = torch.as_tensor(history, dtype=torch.float32, device=self.device)
        obs_t = None if self.observed is None else torch.as_tensor(self.observed, dtype=torch.bool, device=self.device)
        in_offs = torch.arange(self.input_size - 1, -1, -1, dtype=torch.long, device=self.device)
        out_offs = torch.arange(1, h + 1, dtype=torch.long, device=self.device)
        inv_scale = 1.0 / float(ft.NEURAL_SCALE)

        def _slice_batch(ends_np):
            s = torch.as_tensor(ends_np, dtype=torch.long, device=self.device)
            x_idx = torch.clamp(s[:, None] - in_offs[None, :], min=0)
            y_idx = s[:, None] + out_offs[None, :]
            X_raw = y_t[x_idx]
            base = X_raw[:, -1:]
            Xn = (X_raw - base) * inv_scale
            Yn = (y_t[y_idx] - base) * inv_scale
            M = obs_t[y_idx] if obs_t is not None else torch.ones_like(Yn, dtype=torch.bool)
            return Xn.unsqueeze(-1), Yn, base, M

        if len(val_ends) == 0:
            n_steps = min(n_steps, 40)
            val_fn = None
        else:
            val_sub = val_ends if len(val_ends) <= 256 else val_ends[-256:]
            Xv_t, Yv_t, Bv_t, Mv_t = _slice_batch(val_sub)
            val_ones = torch.ones_like(Xv_t)
            def val_fn():
                pr = self._run(Xv_t, ones_mask=val_ones)
                return float(_masked_expert_loss(
                    torch, pr, Yv_t, Mv_t, expert_loss=self.expert_loss, scale_mgdl=ft.NEURAL_SCALE,
                    target_mgdl=Bv_t + Yv_t * ft.NEURAL_SCALE, pred_mgdl=Bv_t + pr * ft.NEURAL_SCALE))

        tr_ones = torch.ones((self.batch_size, self.input_size, 1), dtype=torch.float32, device=self.device)

        def step_fn():
            ends = self.rng.choice(train_ends, self.batch_size)
            Xn_t, Yt, Bt, M = _slice_batch(ends)
            pr = self._run(Xn_t, ones_mask=tr_ones)
            return _masked_expert_loss(
                torch, pr, Yt, M, expert_loss=self.expert_loss, scale_mgdl=ft.NEURAL_SCALE,
                target_mgdl=Bt + Yt * ft.NEURAL_SCALE, pred_mgdl=Bt + pr * ft.NEURAL_SCALE)

        steps = _fit_early_stopping(torch, self.net, self.opt, n_steps, val_fn, step_fn)
        self.fit_log.append(dict(t=t, n_train=len(train_ends), n_val=len(val_ends),
                                 early_stopping=len(val_ends) > 0, steps=steps))

    def predict(self, history):
        Xn, base = ft.neural_windows(history, np.array([len(history) - 1]), self.input_size)
        with self.torch.no_grad():
            return float(self._run(Xn)[0, -1]) * ft.NEURAL_SCALE + float(base[0])


EXPERT_CLASSES = {
    "ARIMA": lambda **kw: StatsForecaster(model_type="arima", **kw),
    "ETS": lambda **kw: StatsForecaster(model_type="ets", **kw),
    "NHITS": lambda **kw: NHITSExpert(**kw),
    "NODE": lambda **kw: NODEExpert(**kw),
    "XGBoost": lambda **kw: XGBoostExpert(**kw),
    "Persistence": lambda **kw: Persistence(**kw),
    "RunningMean": lambda **kw: RunningMean(**kw),
}


def build_experts(names, horizon, context_len, retrain_interval, seed=Seeds.ENGINE, expert_loss="mse"):
    return {n: EXPERT_CLASSES[n](horizon=horizon, context_len=context_len,
                                 retrain_interval=retrain_interval, seed=seed,
                                 expert_loss=expert_loss) for n in names}
