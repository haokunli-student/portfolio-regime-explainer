"""Deterministic multivariate Gaussian HMM regime detector (pure NumPy).

Implements a full-covariance, 2-state Gaussian Hidden Markov Model trained via
Baum-Welch Expectation-Maximization (EM) in the log domain (Rabiner, 1989) with
zero external ML dependencies (no ``hmmlearn`` or ``scipy`` required).

Design choices for fair, leak-free educational evaluation:
- Parameters are fitted **strictly** on the training split (``time_split().train``)
  and frozen for validation and test evaluation.
- Predictions use one-step-ahead **predictive** state probabilities
  ``pi_t = P(s_t | x_0..x_{t-1}) = normalize(alpha_hat_{t-1} @ A)`` (with row 0
  equal to ``startprob``). Neither Viterbi decoding nor smoothed posteriors are
  used, preventing look-ahead bias.
- State labels are aligned unsupervisedly by ascending portfolio variance
  ``w^T Sigma_k w`` so index ``1`` always denotes the higher-volatility (stress)
  state. Post-hoc ``train_label_agreement`` is reported solely as a diagnostic
  and never used for fitting or alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src import config
from src.baseline import equal_weight_returns
from src.data_loader import regime_series, time_split, to_wide_returns

_VEC_ERFC = np.vectorize(math.erfc, otypes=[float])
_LOG_FLOOR = 1e-300


@dataclass(frozen=True)
class GaussianHMMParams:
    """Frozen parameters and optimization metadata for a fitted Gaussian HMM."""

    startprob: np.ndarray
    transmat: np.ndarray
    means: np.ndarray
    covars: np.ndarray
    log_likelihood: float
    n_iter: int
    converged: bool


@dataclass(frozen=True)
class RegimeDetectorResult:
    """Output bundle from fitting and evaluating the aligned Gaussian HMM."""

    params: GaussianHMMParams
    permutation: tuple[int, ...]
    frame: pd.DataFrame
    train_label_agreement: float
    calm_portfolio_vol: float
    stress_portfolio_vol: float


def _logsumexp(arr: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable log-sum-exp using max-shift stabilization."""
    max_val = np.max(arr, axis=axis, keepdims=True)
    shifted = arr - max_val
    out = max_val + np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize non-negative rows to sum to 1, falling back to uniform on zero rows."""
    out = np.asarray(matrix, dtype="float64").copy()
    row_sums = out.sum(axis=1, keepdims=True)
    zero_mask = (row_sums[:, 0] <= 0.0) | (~np.isfinite(row_sums[:, 0]))
    if np.any(zero_mask):
        out[zero_mask] = 1.0 / out.shape[1]
        row_sums = out.sum(axis=1, keepdims=True)
    return out / row_sums


def _log_gaussian(
    x: np.ndarray,
    means: np.ndarray,
    covars: np.ndarray,
    reg_covar: float = config.HMM_REG_COVAR,
) -> np.ndarray:
    """Evaluate multivariate Gaussian log-densities using Cholesky factorization.

    Args:
        x: Observations array of shape ``(T, D)``.
        means: State mean vectors of shape ``(K, D)``.
        covars: State covariance matrices of shape ``(K, D, D)``.
        reg_covar: Diagonal ridge fallback if a covariance is nearly singular.

    Returns:
        Log-emission matrix of shape ``(T, K)``.
    """
    n_obs, n_dim = x.shape
    n_states = means.shape[0]
    log_prob = np.empty((n_obs, n_states), dtype="float64")
    const = n_dim * math.log(2.0 * math.pi)
    eye = np.eye(n_dim, dtype="float64")

    for k in range(n_states):
        cov = 0.5 * (covars[k] + covars[k].T)
        jitter = 0.0
        chol: np.ndarray | None = None
        for _ in range(6):
            try:
                chol = np.linalg.cholesky(cov + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter = max(reg_covar, jitter * 10.0 if jitter > 0.0 else reg_covar)
        if chol is None:
            raise ValueError(f"Covariance matrix for state {k} is not positive definite.")

        diff = x - means[k]
        solved = np.linalg.solve(chol, diff.T)
        maha = np.sum(solved * solved, axis=0)
        log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
        log_prob[:, k] = -0.5 * (const + log_det + maha)
    return log_prob


def normal_cdf(x: np.ndarray | float) -> np.ndarray:
    """Vectorized standard normal CDF computed via ``math.erfc``.

    Args:
        x: Scalar or NumPy array of z-scores.

    Returns:
        Array of probabilities in ``[0.0, 1.0]``.
    """
    arr = np.asarray(x, dtype="float64")
    return 0.5 * np.asarray(_VEC_ERFC(-arr / math.sqrt(2.0)), dtype="float64")


def normal_pdf(x: np.ndarray | float) -> np.ndarray:
    """Vectorized standard normal probability density function.

    Args:
        x: Scalar or NumPy array of z-scores.

    Returns:
        Array of standard normal densities.
    """
    arr = np.asarray(x, dtype="float64")
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * arr * arr)


def mixture_var_es(
    pi: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    alpha: float = config.VAR_ALPHA,
    n_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-step-ahead VaR and ES of a predictive Gaussian mixture.

    Solves ``sum_k pi_{t,k} Phi((q - m_k) / s_k) = 1 - alpha`` via vectorized
    bisection and evaluates closed-form Expected Shortfall on the negative
    return scale.

    Args:
        pi: Predictive state probabilities of shape ``(T, K)``.
        means: Per-state portfolio mean returns of shape ``(K,)``.
        stds: Per-state portfolio volatilities (standard deviations) of shape ``(K,)``.
        alpha: Confidence level (default ``0.95`` for the 5% left tail).
        n_iter: Number of bisection iterations (default ``100``).

    Returns:
        Tuple ``(var, es)`` of 1D float arrays of length ``T``.
    """
    if not (0.5 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly between 0.5 and 1.0, got {alpha}.")
    if np.any(stds <= 0.0) or not np.all(np.isfinite(stds)):
        raise ValueError("All mixture component standard deviations must be positive and finite.")

    pi_arr = np.asarray(pi, dtype="float64")
    m = np.asarray(means, dtype="float64")
    s = np.asarray(stds, dtype="float64")
    n_obs = pi_arr.shape[0]
    tail_q = 1.0 - alpha

    lo = np.full(n_obs, float(np.min(m - 12.0 * s)), dtype="float64")
    hi = np.full(n_obs, float(np.max(m + 12.0 * s)), dtype="float64")

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        z = (mid[:, None] - m[None, :]) / s[None, :]
        cdf = np.sum(pi_arr * normal_cdf(z), axis=1)
        lo = np.where(cdf < tail_q, mid, lo)
        hi = np.where(cdf < tail_q, hi, mid)

    var = 0.5 * (lo + hi)
    z_final = (var[:, None] - m[None, :]) / s[None, :]
    component_tail = m[None, :] * normal_cdf(z_final) - s[None, :] * normal_pdf(z_final)
    es = (1.0 / tail_q) * np.sum(pi_arr * component_tail, axis=1)
    return var, es


def align_states(
    params: GaussianHMMParams,
    weights: np.ndarray,
) -> tuple[GaussianHMMParams, tuple[int, ...]]:
    """Order HMM states by ascending portfolio variance (index 1 = stress).

    This alignment rule is fully unsupervised and deterministic. Note that if
    two states have nearly identical portfolio variances or when ``K > 2``,
    variance ordering alone can become ambiguous and flip labels across seeds.

    Args:
        params: Fitted ``GaussianHMMParams`` instance.
        weights: Portfolio weight vector of shape ``(D,)``.

    Returns:
        Tuple ``(aligned_params, permutation)`` where ``permutation[new] = old``.
    """
    w = np.asarray(weights, dtype="float64")
    port_vars = np.array(
        [float(w @ params.covars[k] @ w) for k in range(params.means.shape[0])],
        dtype="float64",
    )
    order = np.argsort(port_vars, kind="mergesort")
    perm = tuple(int(i) for i in order)

    aligned = GaussianHMMParams(
        startprob=params.startprob[order].copy(),
        transmat=params.transmat[np.ix_(order, order)].copy(),
        means=params.means[order].copy(),
        covars=params.covars[order].copy(),
        log_likelihood=params.log_likelihood,
        n_iter=params.n_iter,
        converged=params.converged,
    )
    return aligned, perm


class GaussianHMM:
    """Full-covariance multivariate Gaussian HMM trained via Baum-Welch EM."""

    def __init__(
        self,
        n_states: int = config.HMM_N_STATES,
        n_init: int = config.HMM_N_INIT,
        max_iter: int = config.HMM_MAX_ITER,
        tol: float = config.HMM_TOL,
        reg_covar: float = config.HMM_REG_COVAR,
        seed: int = config.SEED,
        trans_pseudocount: float = 0.0,
        init_strategy: Literal["quantile", "random"] = "quantile",
    ) -> None:
        """Configure the Gaussian HMM estimator.

        Args:
            n_states: Number of latent regimes (default ``2``).
            n_init: Number of deterministic/seeded EM restarts (default ``3``).
            max_iter: Maximum EM iterations per restart.
            tol: Convergence tolerance on absolute log-likelihood improvement.
            reg_covar: Diagonal ridge added to each covariance matrix in M-step.
            seed: Integer random seed for reproducible restarts.
            trans_pseudocount: Non-negative sticky Dirichlet pseudo-count added
                to the diagonal of expected transition counts in the M-step.
            init_strategy: Initialization mode (``"quantile"`` uses quantile
                seeding for restart 0; ``"random"`` uses random assignments for
                all restarts).
        """
        if n_states < 2:
            raise ValueError(f"n_states must be >= 2, got {n_states}.")
        if n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {n_init}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
        if tol < 0.0:
            raise ValueError(f"tol must be non-negative, got {tol}.")
        if reg_covar <= 0.0:
            raise ValueError(f"reg_covar must be strictly positive, got {reg_covar}.")
        if trans_pseudocount < 0.0:
            raise ValueError(
                f"trans_pseudocount must be non-negative, got {trans_pseudocount}."
            )
        if init_strategy not in ("quantile", "random"):
            raise ValueError(
                f"init_strategy must be 'quantile' or 'random', got {init_strategy!r}."
            )

        self.n_states = int(n_states)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)
        self.seed = int(seed)
        self.trans_pseudocount = float(trans_pseudocount)
        self.init_strategy: Literal["quantile", "random"] = init_strategy
        self.params_: GaussianHMMParams | None = None

    def _validate_x(self, x: np.ndarray) -> np.ndarray:
        """Validate 2D finite float observation array."""
        arr = np.asarray(x, dtype="float64")
        if arr.ndim != 2 or arr.shape[0] < self.n_states or arr.shape[1] < 1:
            raise ValueError(
                f"Expected 2D array with at least {self.n_states} rows, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation matrix contains non-finite values.")
        return arr

    def _forward_log(
        self,
        log_b: np.ndarray,
        startprob: np.ndarray,
        transmat: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Compute log-domain forward variables ``log_alpha`` and log-likelihood."""
        n_obs, n_states = log_b.shape
        log_pi = np.log(np.clip(startprob, _LOG_FLOOR, 1.0))
        log_a = np.log(np.clip(transmat, _LOG_FLOOR, 1.0))
        log_alpha = np.empty((n_obs, n_states), dtype="float64")
        log_alpha[0] = log_pi + log_b[0]

        for t in range(1, n_obs):
            prev = log_alpha[t - 1][:, None] + log_a
            log_alpha[t] = _logsumexp(prev, axis=0) + log_b[t]

        ll = float(_logsumexp(log_alpha[-1], axis=0))
        return log_alpha, ll

    def _backward_log(self, log_b: np.ndarray, transmat: np.ndarray) -> np.ndarray:
        """Compute log-domain backward variables ``log_beta``."""
        n_obs, n_states = log_b.shape
        log_a = np.log(np.clip(transmat, _LOG_FLOOR, 1.0))
        log_beta = np.zeros((n_obs, n_states), dtype="float64")

        for t in range(n_obs - 2, -1, -1):
            nxt = log_a + (log_b[t + 1] + log_beta[t + 1])[None, :]
            log_beta[t] = _logsumexp(nxt, axis=1)
        return log_beta

    def _init_params(
        self,
        x: np.ndarray,
        init_idx: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build initial HMM parameters for one EM restart."""
        n_obs, n_dim = x.shape
        k = self.n_states
        eye = np.eye(n_dim, dtype="float64")

        if init_idx == 0 and self.init_strategy == "quantile":
            abs_port = np.abs(np.mean(x, axis=1))
            if k == 2:
                cut = float(np.quantile(abs_port, 0.80))
                labels = (abs_port >= cut).astype("int64")
            else:
                edges = np.quantile(abs_port, np.linspace(0.0, 1.0, k + 1)[1:-1])
                labels = np.digitize(abs_port, edges).astype("int64")
        else:
            labels = rng.integers(0, k, size=n_obs, dtype="int64")

        # Guarantee every state has at least one assigned row initially.
        for state in range(k):
            if not np.any(labels == state):
                labels[state % n_obs] = state

        global_mean = np.mean(x, axis=0)
        global_cov = np.cov(x, rowvar=False, ddof=0)
        if np.ndim(global_cov) == 0:
            global_cov = np.array([[float(global_cov)]], dtype="float64")
        global_cov = global_cov + self.reg_covar * eye

        means = np.empty((k, n_dim), dtype="float64")
        covars = np.empty((k, n_dim, n_dim), dtype="float64")
        for state in range(k):
            subset = x[labels == state]
            if subset.shape[0] >= 2:
                means[state] = np.mean(subset, axis=0)
                cov = np.cov(subset, rowvar=False, ddof=0)
                if np.ndim(cov) == 0:
                    cov = np.array([[float(cov)]], dtype="float64")
                covars[state] = 0.5 * (cov + cov.T) + self.reg_covar * eye
            else:
                means[state] = global_mean.copy()
                covars[state] = global_cov.copy()

        startprob = np.full(k, 1.0 / k, dtype="float64")
        if k == 2:
            transmat = np.array([[0.95, 0.05], [0.05, 0.95]], dtype="float64")
        else:
            off_diag = 0.05 / (k - 1)
            transmat = np.full((k, k), off_diag, dtype="float64")
            np.fill_diagonal(transmat, 0.95)
        return startprob, transmat, means, covars

    def _fit_single(
        self,
        x: np.ndarray,
        init_idx: int,
        rng: np.random.Generator,
    ) -> GaussianHMMParams:
        """Run Baum-Welch EM from one initialization."""
        n_obs, n_dim = x.shape
        k = self.n_states
        eye = np.eye(n_dim, dtype="float64")
        startprob, transmat, means, covars = self._init_params(x, init_idx, rng)

        prev_ll = -math.inf
        curr_ll = -math.inf
        converged = False
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            log_b = _log_gaussian(x, means, covars, reg_covar=self.reg_covar)
            log_alpha, curr_ll = self._forward_log(log_b, startprob, transmat)
            if not math.isfinite(curr_ll):
                raise ValueError("HMM log-likelihood became non-finite during EM.")

            if iteration > 1 and abs(curr_ll - prev_ll) < self.tol:
                converged = True
                break
            prev_ll = curr_ll

            log_beta = self._backward_log(log_b, transmat)
            log_gamma = log_alpha + log_beta - curr_ll
            log_gamma -= _logsumexp(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)

            log_a = np.log(np.clip(transmat, _LOG_FLOOR, 1.0))
            xi_sum = np.zeros((k, k), dtype="float64")
            for t in range(n_obs - 1):
                log_xi = (
                    log_alpha[t][:, None]
                    + log_a
                    + (log_b[t + 1] + log_beta[t + 1])[None, :]
                    - curr_ll
                )
                xi_sum += np.exp(log_xi)

            new_start = gamma[0] / np.maximum(np.sum(gamma[0]), _LOG_FLOOR)
            if self.trans_pseudocount > 0.0:
                new_trans = _normalize_rows(
                    xi_sum + self.trans_pseudocount * np.eye(k, dtype="float64")
                )
            else:
                new_trans = _normalize_rows(xi_sum)

            nk = np.sum(gamma, axis=0)
            new_means = means.copy()
            new_covars = covars.copy()
            for state in range(k):
                if nk[state] > 1e-8:
                    mu = np.sum(gamma[:, state : state + 1] * x, axis=0) / nk[state]
                    diff = x - mu
                    cov = ((diff.T * gamma[:, state]) @ diff) / nk[state]
                    cov = 0.5 * (cov + cov.T) + self.reg_covar * eye
                    new_means[state] = mu
                    new_covars[state] = cov

            startprob, transmat, means, covars = new_start, new_trans, new_means, new_covars

        # Evaluate final log-likelihood under the returned parameters.
        log_b_final = _log_gaussian(x, means, covars, reg_covar=self.reg_covar)
        _, final_ll = self._forward_log(log_b_final, startprob, transmat)
        if not math.isfinite(final_ll):
            raise ValueError("Final HMM log-likelihood is non-finite.")

        return GaussianHMMParams(
            startprob=startprob,
            transmat=transmat,
            means=means,
            covars=covars,
            log_likelihood=final_ll,
            n_iter=n_iter,
            converged=converged,
        )

    def fit(self, x: np.ndarray) -> GaussianHMM:
        """Fit the HMM using multiple deterministic/seeded EM restarts.

        Keeps the restart achieving the highest log-likelihood (ties broken by
        the lowest initialization index).

        Args:
            x: Training observations array of shape ``(T, D)``.

        Returns:
            ``self`` with ``self.params_`` populated.
        """
        arr = self._validate_x(x)
        rng = np.random.default_rng(self.seed)

        best_params: GaussianHMMParams | None = None
        for init_idx in range(self.n_init):
            candidate = self._fit_single(arr, init_idx=init_idx, rng=rng)
            if best_params is None or candidate.log_likelihood > best_params.log_likelihood:
                best_params = candidate

        if best_params is None or not math.isfinite(best_params.log_likelihood):
            raise ValueError("GaussianHMM failed to produce finite fitted parameters.")

        self.params_ = best_params
        return self

    def _require_params(self) -> GaussianHMMParams:
        """Return fitted parameters or raise if ``fit`` has not been called."""
        if self.params_ is None:
            raise ValueError("GaussianHMM must be fitted before scoring or predicting.")
        return self.params_

    def score(self, x: np.ndarray) -> float:
        """Compute total sequence log-likelihood under the frozen parameters.

        Args:
            x: Observations array of shape ``(T, D)``.

        Returns:
            Scalar log-likelihood.
        """
        params = self._require_params()
        arr = self._validate_x(x)
        log_b = _log_gaussian(arr, params.means, params.covars, reg_covar=self.reg_covar)
        _, ll = self._forward_log(log_b, params.startprob, params.transmat)
        return ll

    def filter_proba(self, x: np.ndarray) -> np.ndarray:
        """Compute causal filtered state probabilities ``P(s_t | x_0..x_t)``.

        Args:
            x: Observations array of shape ``(T, D)``.

        Returns:
            Probability matrix of shape ``(T, K)``.
        """
        params = self._require_params()
        arr = self._validate_x(x)
        log_b = _log_gaussian(arr, params.means, params.covars, reg_covar=self.reg_covar)
        log_alpha, _ = self._forward_log(log_b, params.startprob, params.transmat)
        log_alpha_norm = log_alpha - _logsumexp(log_alpha, axis=1, keepdims=True)
        return _normalize_rows(np.exp(log_alpha_norm))

    def predict_proba_next(self, x: np.ndarray) -> np.ndarray:
        """Compute one-step-ahead predictive probabilities ``P(s_t | x_0..x_{t-1})``.

        Row ``0`` uses ``startprob``. Row ``t >= 1`` propagates ``filter_proba[t-1]``
        through ``transmat``, ensuring zero look-ahead bias.

        Args:
            x: Observations array of shape ``(T, D)``.

        Returns:
            Predictive state probability matrix of shape ``(T, K)``.
        """
        params = self._require_params()
        alpha_hat = self.filter_proba(x)
        pred = np.empty_like(alpha_hat)
        pred[0] = params.startprob / np.sum(params.startprob)
        if alpha_hat.shape[0] > 1:
            pred[1:] = _normalize_rows(alpha_hat[:-1] @ params.transmat)
        return pred


def apply_hysteresis(
    p: np.ndarray,
    threshold_on: float,
    threshold_off: float,
) -> np.ndarray:
    """Apply a causal two-threshold hysteresis rule to stress probabilities.

    Starts in calm state ``0``. Switches ``0 -> 1`` when ``p > threshold_on``
    and switches ``1 -> 0`` when ``p <= threshold_off``. When
    ``threshold_on == threshold_off``, this reduces exactly to
    ``(p > threshold_on)``.

    Args:
        p: 1D array of predictive stress probabilities in ``[0.0, 1.0]``.
        threshold_on: Upper entry threshold for switching into stress (``1``).
        threshold_off: Lower exit threshold for returning to calm (``0``).

    Returns:
        1D ``int64`` array of predicted regime labels in ``{0, 1}``.
    """
    if not (0.0 <= threshold_off <= threshold_on <= 1.0):
        raise ValueError(
            "Thresholds must satisfy 0.0 <= threshold_off <= threshold_on <= 1.0, "
            f"got threshold_on={threshold_on}, threshold_off={threshold_off}."
        )
    probs = np.asarray(p, dtype="float64")
    if probs.ndim != 1:
        raise ValueError(f"Expected 1D probability array, got shape {probs.shape}.")

    out = np.zeros(probs.shape[0], dtype="int64")
    state = 0
    for idx in range(probs.shape[0]):
        val = float(probs[idx])
        if state == 0 and val > threshold_on:
            state = 1
        elif state == 1 and val <= threshold_off:
            state = 0
        out[idx] = state
    return out


def fit_regime_detector(
    df: pd.DataFrame,
    *,
    seed: int = config.SEED,
    reg_covar: float = config.HMM_REG_COVAR,
    trans_pseudocount: float = 0.0,
    n_init: int = config.HMM_N_INIT,
    init_strategy: Literal["quantile", "random"] = "quantile",
    threshold_on: float = config.HMM_STRESS_PROB_THRESHOLD,
    threshold_off: float | None = None,
) -> RegimeDetectorResult:
    """Fit the 2-state Gaussian HMM strictly on train and predict causally.

    Default arguments reproduce the Day 3–6 HMM v1 baseline bit-for-bit.

    Args:
        df: Validated long-format price/return DataFrame.
        seed: Fixed integer seed for reproducible EM initialization.
        reg_covar: Diagonal ridge added to state covariance matrices in M-step.
        trans_pseudocount: Sticky Dirichlet pseudo-count added to diagonal
            transition counts in M-step.
        n_init: Number of EM restarts.
        init_strategy: Initialization mode (``"quantile"`` or ``"random"``).
        threshold_on: Upper hysteresis entry threshold for stress state ``1``.
        threshold_off: Lower hysteresis exit threshold for calm state ``0``.
            Defaults to ``threshold_on`` (single-threshold rule).

    Returns:
        ``RegimeDetectorResult`` with aligned frozen parameters, causal
        prediction frame, and diagnostic training-period agreement.
    """
    eff_off = threshold_on if threshold_off is None else threshold_off
    wide = to_wide_returns(df)
    port_ret = equal_weight_returns(wide)
    true_regime = regime_series(df).reindex(wide.index)

    n_assets = wide.shape[1]
    weights = np.full(n_assets, 1.0 / n_assets, dtype="float64")

    splits = time_split(wide)
    x_train = splits.train.to_numpy(dtype="float64")
    x_all = wide.to_numpy(dtype="float64")

    model = GaussianHMM(
        n_states=config.HMM_N_STATES,
        n_init=n_init,
        max_iter=config.HMM_MAX_ITER,
        tol=config.HMM_TOL,
        reg_covar=reg_covar,
        seed=seed,
        trans_pseudocount=trans_pseudocount,
        init_strategy=init_strategy,
    ).fit(x_train)

    assert model.params_ is not None
    aligned_params, perm = align_states(model.params_, weights=weights)
    model.params_ = aligned_params

    # Portfolio-level Gaussian distribution per aligned state: N(m_k, s_k^2).
    state_means = np.array(
        [float(weights @ aligned_params.means[k]) for k in range(config.HMM_N_STATES)],
        dtype="float64",
    )
    state_stds = np.array(
        [
            math.sqrt(max(float(weights @ aligned_params.covars[k] @ weights), 1e-18))
            for k in range(config.HMM_N_STATES)
        ],
        dtype="float64",
    )

    pi_next = model.predict_proba_next(x_all)
    p_stress = np.clip(pi_next[:, 1], 0.0, 1.0)
    regime_pred = apply_hysteresis(
        p_stress,
        threshold_on=threshold_on,
        threshold_off=eff_off,
    )

    var_arr, es_arr = mixture_var_es(
        pi=pi_next,
        means=state_means,
        stds=state_stds,
        alpha=config.VAR_ALPHA,
    )

    frame = pd.DataFrame(
        {
            "portfolio_return": port_ret.to_numpy(dtype="float64"),
            "var": var_arr,
            "es": es_arr,
            "breach": (port_ret.to_numpy(dtype="float64") < var_arr).astype("int64"),
            "regime_true": true_regime.to_numpy(dtype="int64"),
            "regime_pred": regime_pred,
            "p_stress": p_stress,
        },
        index=wide.index,
    )
    frame.index.name = "date"

    train_idx = splits.train.index
    train_agreement = float(
        np.mean(
            frame.loc[train_idx, "regime_pred"].to_numpy()
            == frame.loc[train_idx, "regime_true"].to_numpy()
        )
    )

    return RegimeDetectorResult(
        params=aligned_params,
        permutation=perm,
        frame=frame,
        train_label_agreement=train_agreement,
        calm_portfolio_vol=float(state_stds[0]),
        stress_portfolio_vol=float(state_stds[1]),
    )
