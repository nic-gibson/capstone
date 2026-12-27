import contextlib
import csv
import os
import re
import warnings
from collections import Counter

import numpy as np
import torch
from botorch.acquisition.analytic import (
    ExpectedImprovement,
    PosteriorMean,
    PosteriorStandardDeviation,
    ProbabilityOfImprovement,
    UpperConfidenceBound,
)
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

_DTYPE = torch.double
_DEVICE = torch.device("cpu")


def use_cuda(enable=True, verbose=True):
    """Run GP fitting and acquisition on the GPU when one is available.

    Call once, near the top of a notebook. Falls back to the CPU when
    `torch.cuda.is_available()` is False (or `enable=False`), so a notebook
    runs unchanged on a machine without a GPU. ROCm builds of PyTorch expose
    AMD GPUs through the same `torch.cuda` API. Numpy in and out is unchanged;
    only where the tensors live moves.

    Returns the torch.device now in use.
    """
    global _DEVICE
    _DEVICE = torch.device("cuda" if enable and torch.cuda.is_available() else "cpu")
    if verbose:
        if _DEVICE.type == "cuda":
            backend = f"ROCm {torch.version.hip}" if torch.version.hip else f"CUDA {torch.version.cuda}"
            print(f"bayes_tools: using GPU {torch.cuda.get_device_name(_DEVICE)} ({backend})")
        else:
            print("bayes_tools: using CPU" + (" (no CUDA device available)" if enable else ""))
    return _DEVICE


def _tensor(a):
    """numpy -> float64 tensor on the current device."""
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=_DTYPE, device=_DEVICE)

# BoTorch advises LogExpectedImprovement on every EI construction. EI is kept
# deliberately (log-EI would change the surface the project's EI findings were
# measured on), so this one advisory is silenced rather than repeated per call.
warnings.filterwarnings("ignore", message="(?s).*LogExpectedImprovement.*")

# Rows evaluated per batch in _score and BoTorchGP.predict. Large grids (e.g.
# compute_iteration_diagnostics' 40**4 = 2.6M points) otherwise allocate GBs
# in one go, which exhausts GPU memory.
_CHUNK = 50_000


def _score(acq, X):
    """Evaluate a BoTorch acquisition at each row of X, original units (numpy in, numpy out)."""
    X = np.atleast_2d(X)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), _CHUNK):
            X_t = _tensor(X[i:i + _CHUNK]).unsqueeze(-2)  # (n, q=1, d)
            out.append(acq(X_t).detach().cpu().numpy().ravel())
    return np.concatenate(out)


def _make_acq(acquisition, gp, y_best=None, kappa=5.0, xi=0.01, maximize=True):
    """Build the BoTorch analytic acquisition object for `acquisition`.

    BoTorch's UCB takes `beta = kappa**2`; PI/EI take `best_f`, so the absolute
    margin `xi` (raw y-units) is folded in as `best_f = y_best +/- xi`.
    """
    model = gp.model
    if acquisition == "ucb":
        return UpperConfidenceBound(model, beta=kappa ** 2, maximize=maximize)
    if acquisition == "exploit":
        return PosteriorMean(model, maximize=maximize)
    if acquisition == "max_variance":
        return PosteriorStandardDeviation(model, maximize=True)
    best_f = y_best + xi if maximize else y_best - xi
    cls = ProbabilityOfImprovement if acquisition == "pi" else ExpectedImprovement
    return cls(model, best_f=best_f, maximize=maximize)


def ucb_acquisition(X, gp, kappa=5.0, maximize=True):
    """
    Upper Confidence Bound. Exploration-heavy by default (large kappa).
    Returns higher values for points that should be evaluated next.
    """
    return _score(_make_acq("ucb", gp, kappa=kappa, maximize=maximize), X)


def max_variance_acquisition(X, gp):
    """
    Pure exploration: score is just the predictive standard deviation.
    Ignores the predicted mean entirely.
    """
    return _score(_make_acq("max_variance", gp), X)


def exploit_acquisition(X, gp, maximize=True):
    """
    Pure exploitation: score is just the predicted mean. Ignores
    uncertainty entirely -- the counterpart to `max_variance_acquisition`.
    Always pushes toward the GP's current best guess rather than toward
    unexplored regionsd.
    """
    return _score(_make_acq("exploit", gp, maximize=maximize), X)


def pi_acquisition(X, gp, y_best, xi=0.01, maximize=True):
    """
    Probability of Improvement. Returns the probability, under the GP's
    posterior, that a point beats the best observation so far by at
    least `xi`. More exploitative than UCB. Looks at chance of improving at all.

    Parameters
    ----------
    X : np.ndarray
        Input points to score, in original units.
    gp : fitted BoTorchGP (from fit_gp)
    y_best : float
        Best observed y value so far (max(y) if maximizing, min(y) if
        minimizing). 
    xi : float
        Small "improvement margin" (in raw y-units). 
    maximize : bool
        Is  the underlying function is being maximised?

    Returns
    -------
    scores : np.ndarray
        Probability of improvement at each point, in [0, 1].
    """
    return _score(_make_acq("pi", gp, y_best=y_best, xi=xi, maximize=maximize), X)


def ei_acquisition(X, gp, y_best, xi=0.01, maximize=True):
    """
    Expected Improvement. Balanced

    Parameters
    ----------
    X : np.ndarray
        Input points to score, in original units.
    gp : fitted BoTorchGP (from fit_gp)
    y_best : float
        Best observed y value so far (max(y) if maximizing, min(y) if
        minimizing).
    xi : float
        Small "improvement margin" (in raw y-units).
    maximize : bool
        Whether the underlying function is being maximised.

    Returns
    -------
    scores : np.ndarray
        Expected improvement at each point, in raw y-units (>= 0).
    """
    return np.maximum(
        _score(_make_acq("ei", gp, y_best=y_best, xi=xi, maximize=maximize), X), 0.0
    )


_ACQUISITIONS = {
    "ucb": ucb_acquisition,
    "max_variance": max_variance_acquisition,
    "exploit": exploit_acquisition,
    "pi": pi_acquisition,
    "ei": ei_acquisition,
}




def initial_bounds(X, pad_fraction=1.0, lower_limit=None, upper_limit=None):
    """
    Construct a generous starting box from observed data alone, for use
    when you have no real knowledge about valid input ranges.


    Parameters
    ----------
    X : np.ndarray, shape (n_samples, D)
    pad_fraction : float
        Fraction of the observed range to add on *each* side.
    lower_limit, upper_limit : float or array-like, optional
        Hard floor/ceiling the padded bounds are not allowed to cross,
        applied per-dimension after padding .

    Returns
    -------
    bounds : np.ndarray, shape (D, 2)
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    low = X.min(axis=0)
    high = X.max(axis=0)
    span = high - low
    low_pad = low - pad_fraction * span
    high_pad = high + pad_fraction * span
    if lower_limit is not None:
        low_pad = np.maximum(low_pad, lower_limit)
    if upper_limit is not None:
        high_pad = np.minimum(high_pad, upper_limit)
    return np.column_stack([low_pad, high_pad])


def clip_bounds(bounds, lower_limit=None, upper_limit=None):
    """
    Clip an existing bounds array to a known hard floor/ceiling per
    dimension, without recomputing it from data. We know that X is never negative
    so this is useful

    Parameters
    ----------
    bounds : array-like, shape (D, 2)
    lower_limit, upper_limit : float or array-like, optional

    Returns
    -------
    bounds : np.ndarray, shape (D, 2)
    """
    bounds = np.asarray(bounds, dtype=float).copy()
    if lower_limit is not None:
        bounds[:, 0] = np.maximum(bounds[:, 0], lower_limit)
    if upper_limit is not None:
        bounds[:, 1] = np.minimum(bounds[:, 1], upper_limit)
    return bounds


def validate_bounds_consistency(X, bounds):
    """
    Sanity-check that every observed X point actually falls within
    `bounds`. 

    Raises
    ------
    ValueError
        If any observed X value falls outside `bounds`, naming which
        dimension(s) are affected.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    bounds = np.asarray(bounds, dtype=float)
    below = X < bounds[:, 0]
    above = X > bounds[:, 1]
    if below.any() or above.any():
        bad_dims = sorted(set(np.where(below | above)[1]))
        raise ValueError(
            f"Some observed X values fall outside `bounds` in dimension(s) "
            f"{bad_dims}. Check that bounds reflect the true valid domain "
            "(e.g. a known floor/ceiling clipped via clip_bounds/initial_bounds)."
        )



def _maximize_acq(acq, bounds, n_restarts, random_state, fixed_features=None):
    """Maximise a BoTorch acquisition over `bounds` (D, 2), original units, with
    `optimize_acqf` (multi-start, gradient-based). `fixed_features` is
    {axis: value} for axes held constant. Returns (x, value)."""
    if random_state is not None:
        torch.manual_seed(random_state)
    bounds_t = _tensor(bounds).T  # (2, D)
    x, val = optimize_acqf(
        acq, bounds=bounds_t, q=1, num_restarts=n_restarts, raw_samples=max(100, 20 * n_restarts),
        fixed_features=fixed_features,
    )
    return x.detach().cpu().numpy().ravel(), float(val)


def maximize_acquisition(
    gp, bounds, acquisition="ucb", y_best=None, kappa=5.0, xi=0.01, maximize=True,
    fixed_features=None, n_restarts=25, random_state=None,
):
    """
    Maximise an acquisition on an ALREADY-FITTED `gp` (unlike
    `generate_next_point`, which fits first), optionally holding axes fixed.

    fixed_features : dict {axis: value in original units}, optional
        Axes held at the given value while the rest are searched -- e.g. the
        incumbent's coordinates on the flat axes.

    Returns
    -------
    x_next : np.ndarray, shape (D,), original units
    value : float, the acquisition value there
    """
    acq = _make_acq(acquisition, gp, y_best=y_best, kappa=kappa, xi=xi, maximize=maximize)
    return _maximize_acq(acq, bounds, n_restarts, random_state, fixed_features)


def generate_next_point(
    X,
    y,
    bounds,
    acquisition="ucb",
    kappa=5.0,
    xi=0.01,
    maximize=True,
    n_restarts=25,
    random_state=None,
    gp_kwargs=None,
):
    """
    Given existing observations (X, y) for an unknown function of dimension
    D, fit (or reuse) a GP and propose the next point to evaluate by
    maximising an exploration-weighted acquisition function.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, D)
    y : np.ndarray, shape (n_samples,)
    bounds : array-like, shape (D, 2)
        [(low, high), ...] per dimension.
    acquisition : {"ucb", "max_variance", "exploit", "pi", "ei"}
    kappa : float
        Exploration weight, only used for "ucb". Higher = more exploration.
    xi : float
        Improvement margin, used by "pi" and "ei" (Probability/Expected
        Improvement). 
    maximize : bool
        Whether the underlying black-box function is being maximised
     n_restarts : int
        Number of random multi-starts for optimising the acquisition
        function - more restarts helps in 6D-8D problems.
    random_state : int or None
    gp_kwargs : dict, optional
        Extra keyword arguments forwarded to `fit_gp`
        
    Returns
    -------
    x_next : np.ndarray, shape (D,)
        Next point to evaluate, in the original (unnormalised) units.
    gp : GaussianProcessRegressor
        The fitted GP for diagnostics and reporting.
    """
    if acquisition not in _ACQUISITIONS:
        raise ValueError(f"Unknown acquisition '{acquisition}'. Choose from {list(_ACQUISITIONS)}.")

    bounds_arr = np.asarray(bounds, dtype=float)
    d = bounds_arr.shape[0]

    X = np.atleast_2d(np.asarray(X, dtype=float))

    gp_kwargs = gp_kwargs or {}
    gp = fit_gp(X, y, bounds_arr, random_state=random_state, **gp_kwargs)

    y_arr = np.asarray(y, dtype=float).ravel()
    y_best = y_arr.max() if maximize else y_arr.min()
    acq = _make_acq(acquisition, gp, y_best=y_best, kappa=kappa, xi=xi, maximize=maximize)
    x_next, _ = _maximize_acq(acq, bounds_arr, n_restarts, random_state)
    return x_next, gp



def fit_gp(
    X,
    y,
    bounds,
    alpha=1e-8,
    n_restarts_optimizer=10,
    random_state=None,
    noise_level=1e-2,
    noise_level_bounds=(1e-6, 1e1),
    length_scale=0.3,
    length_scale_bounds=(1e-2, 10.0),
    nu=2.5,
):
    """
    Fit a Gaussian Process surrogate to observed data for a function of
    arbitrary dimensionality D (inferred automatically from X.shape[1]).

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, D)
        Observed input points.
    y : np.ndarray, shape (n_samples,)
        Observed function values.
    bounds : array-like, shape (D, 2)
        [(low, high), ...] per input dimension. Used to normalise inputs.
    alpha : float
        Accepted for compatibility and ignored -- GPyTorch adds its own
        jitter when factorising the kernel.
    n_restarts_optimizer : int
        Accepted for compatibility and ignored -- `fit_gpytorch_mll` does a
        single L-BFGS fit from the initial hyperparameters (retrying only if
        it fails), with no random restarts.
    random_state : int or None
    noise_level : float
        Initial guess for the observation noise variance, in normalised
        y-units. This is a starting point for optimisation, not a fixed
        assumption -- the fit will adjust it to fit the data via maximum
        marginal likelihood. 
    noise_level_bounds : tuple
        (low, high) bounds the noise level is allowed to move within
        during optimisation.
    length_scale : float
        Initial guess for the RBF length-scale, in normalised [0, 1]
        input units.
    length_scale_bounds : tuple
        (low, high) bounds the length-scale is allowed to move within.
        The lower bound matters most for noisy data: without a floor,
        the optimiser can shrink the length-scale toward zero and simply
        interpolate through every noisy point instead of learning the
        underlying trend.
    nu : float
        Smoothness parameter for the Matern kernel.

    Returns
    -------
    gp : BoTorchGP
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    d = X.shape[1]

    if X.shape[0] < 2:
        raise ValueError("Need at least 2 observations to fit a useful GP.")

    if random_state is not None:
        torch.manual_seed(random_state)

    bounds_arr = np.asarray(bounds, dtype=float)
    train_X = _tensor(X)
    train_y = _tensor(y).unsqueeze(-1)

    # Same model as the old sklearn one -- ConstantKernel * Matern(ARD) + noise,
    # y standardised internally -- with no priors, so it is plain maximum
    # marginal likelihood. Hyperparameter constraints are Interval(lo, hi).
    covar = ScaleKernel(
        MaternKernel(nu=nu, ard_num_dims=d, lengthscale_constraint=Interval(*length_scale_bounds)),
        outputscale_constraint=Interval(1e-2, 1e2),
    )
    likelihood = GaussianLikelihood(noise_constraint=Interval(*noise_level_bounds))
    model = SingleTaskGP(
        train_X, train_y, likelihood=likelihood, covar_module=covar,
        outcome_transform=Standardize(m=1),
        input_transform=Normalize(d, bounds=_tensor(bounds_arr).T),
    ).to(_DEVICE)  # the kernel and likelihood are built on the CPU
    covar.base_kernel.lengthscale = _tensor(
        np.broadcast_to(np.asarray(length_scale, dtype=float), (d,)).copy()
    ).reshape(1, d)
    covar.outputscale = 1.0
    likelihood.noise = noise_level

    fit_gpytorch_mll(ExactMarginalLogLikelihood(likelihood, model))
    model.eval()
    return BoTorchGP(model)


class BoTorchGP:
    """Thin wrapper around a fitted BoTorch `SingleTaskGP`.

    Keeps the small surface the rest of the project uses: `predict` (numpy in,
    numpy out, original input and y units -- `Standardize` is undone by BoTorch),
    plus the fitted hyperparameters. The BoTorch model itself is `.model`.
    """

    def __init__(self, model):
        self.model = model

    def predict(self, X, return_std=False):
        X = np.atleast_2d(X)
        mu, var = [], []
        with torch.no_grad():
            for i in range(0, len(X), _CHUNK):
                post = self.model.posterior(_tensor(X[i:i + _CHUNK]).unsqueeze(-2))  # (n, q=1, d)
                mu.append(post.mean.cpu().numpy().ravel())
                if return_std:
                    var.append(post.variance.cpu().numpy().ravel())
        mu = np.concatenate(mu)
        if not return_std:
            return mu
        return mu, np.sqrt(np.maximum(np.concatenate(var), 0.0))

    @property
    def length_scales(self):
        return self.model.covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel().astype(float)

    @property
    def noise_level(self):
        return float(self.model.likelihood.noise.detach().item())

    @property
    def noise_std(self):
        """Fitted observation-noise std in the units of the y the GP was fit on.

        `noise_level` is a variance in standardised y-units; this undoes the
        `Standardize` outcome transform.
        """
        y_std = float(self.model.outcome_transform.stdvs.detach().item())
        return float(np.sqrt(self.noise_level)) * y_std

    @property
    def noise_at_lower_bound(self):
        """True when the noise sits on its constraint's floor: the fit could not
        tell noise from zero, so `noise_std` is a floor, not a measurement."""
        lo = float(self.model.likelihood.noise_covar.raw_noise_constraint.lower_bound.item())
        return self.noise_level <= lo * 1.01

    @property
    def outputscale(self):
        return float(self.model.covar_module.outputscale.detach().item())

    @property
    def kernel_(self):
        """Printable summary of the fitted kernel (standardised-y units)."""
        ls = np.array2string(self.length_scales, precision=4, separator=", ")
        return (f"{self.outputscale:.4g} * Matern(length_scale={ls}, nu="
                f"{self.model.covar_module.base_kernel.nu}) + WhiteKernel(noise_level={self.noise_level:.4g})")


def _extract_kernel_params(gp):
    return float(np.mean(gp.length_scales)), gp.noise_level


def _acq_dispatch(acquisition, gp, y_obs, kappa, xi, maximize):
    """Build (acq_fn, acq_kwargs) the same way generate_next_point does,
    so the logged acquisition value matches what was actually optimised."""
    if acquisition == "ucb":
        return ucb_acquisition, {"kappa": kappa, "maximize": maximize}
    elif acquisition == "exploit":
        return exploit_acquisition, {"maximize": maximize}
    elif acquisition in ("pi", "ei"):
        y_best = y_obs.max() if maximize else y_obs.min()
        fn = pi_acquisition if acquisition == "pi" else ei_acquisition
        return fn, {"y_best": y_best, "xi": xi, "maximize": maximize}
    else:
        return max_variance_acquisition, {}



def get_length_scales(gp):
    """
    Per-dimension Matern length-scales learned by an ARD-fitted GP (see
    `fit_gp`). Shape (D,) regardless of whether the kernel ended up
    isotropic or anisotropic.
    """
    return gp.length_scales


def loo_predictions(X, y, bounds, gp_kwargs=None):
    """
    Leave-one-out cross-validated GP predictions: refit the GP once per
    observation, each time leaving that observation out, and predict at
    the left-out point using the rest. Using this as part of the acquistion testing. 

    This refits the GP n times, so for larger datasets (dozens of
    points) it will be expensiv

    Parameters
    ----------
    X : np.ndarray, shape (n, D)
    y : np.ndarray, shape (n,)
    bounds : array-like, shape (D, 2)
    gp_kwargs : dict, optional
        Forwarded to `fit_gp` for every refit (e.g. {"n_restarts_optimizer": 20}).

    Returns
    -------
    pred_mean, pred_std : np.ndarray, shape (n,)
        LOO-predicted mean/std at each point, same order as X/y.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    if n < 4:
        raise ValueError(
            "Need at least 4 observations for a meaningful LOO-CV check "
            f"(got {n})."
        )
    gp_kwargs = gp_kwargs or {}
    bounds_arr = np.asarray(bounds, dtype=float)

    pred_mean = np.full(n, np.nan)
    pred_std = np.full(n, np.nan)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[:] = True
        mask[i] = False
        gp_i = fit_gp(X[mask], y[mask], bounds_arr, **gp_kwargs)
        mu, sigma = gp_i.predict(X[i:i + 1], return_std=True)
        pred_mean[i], pred_std[i] = mu[0], sigma[0]

    return pred_mean, pred_std


# ---------------------------------------------------------------------------
# Appending new observations
# ---------------------------------------------------------------------------

def append_observations(X, y, new_X, new_y):
    """
    Append newly-arrived observations to the existing dataset.

    Parameters
    ----------
    X : np.ndarray, shape (n, D)
        Existing inputs (e.g. the initial batch, or the result of a
        previous append_observations call).
    y : np.ndarray, shape (n,)
        Existing observed values.
    new_X : np.ndarray, shape (m, D) or (D,)
        Newly observed input(s). A single point of shape (D,) is
        accepted and reshaped automatically.
    new_y : np.ndarray, shape (m,) or scalar
        Newly observed value(s), matching new_X row for row.

    Returns
    -------
    X_updated, y_updated : np.ndarray
        The concatenated arrays, in the order given (existing rows
        first, then new_X/new_y appended in the order provided). Several
        of the diagnostic tools below (see `compute_iteration_diagnostics`)
        assume this row order reflects the actual chronological order
        points were evaluated in, so don't reorder rows after appending.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    new_X = np.atleast_2d(np.asarray(new_X, dtype=float))
    new_y = np.atleast_1d(np.asarray(new_y, dtype=float)).ravel()

    if new_X.shape[0] != new_y.shape[0]:
        raise ValueError(
            f"new_X has {new_X.shape[0]} row(s) but new_y has {new_y.shape[0]} "
            "value(s) -- they must match one-for-one."
        )
    if new_X.shape[1] != X.shape[1]:
        raise ValueError(
            f"new_X has dimension {new_X.shape[1]}, but existing X has "
            f"dimension {X.shape[1]}."
        )

    X_updated = np.vstack([X, new_X])
    y_updated = np.append(y, new_y)
    return X_updated, y_updated


# ---------------------------------------------------------------------------
# Iteration-level diagnostics (no persisted log required)
# ---------------------------------------------------------------------------

def compute_iteration_diagnostics(
    X, y, bounds, n_initial,
    acquisition="ucb", kappa=5.0, xi=0.01, maximize=True,
    gp_kwargs=None, domain_grid_n=40,
):
    """
    Rebuild the same per-iteration diagnostics tby replaying the ordered
    (X, y).

    For every point after the first `n_initial` (assumed to be the
    initial batch, arrived together rather than chosen by an acquisition
    function), this refits the GP on everything *before* that point and
    computes what the acquisition value, GP hyperparameters, and uncertainty 
    would have been when it was proposed -- then compares that to the value actually observed.

    Parameters
    ----------
    X : np.ndarray, shape (n, D)
    y : np.ndarray, shape (n,)
    bounds : array-like, shape (D, 2)
    n_initial : int
        Number of rows (from the start) making up the initial batch --
        these are tagged iteration 0 and skipped for acquisition/std
        diagnostics, since nothing was "proposed" for them. Must be >= 2.
    acquisition, kappa, xi, maximize : as in `generate_next_point` --
        should match whatever acquisition was actually used to choose
        each point, for the replayed acquisition value to mean anything.
    gp_kwargs : dict, optional
        Forwarded to `fit_gp` on every refit.
    domain_grid_n : int
        Resolution per axis for the domain-average-uncertainty grid.

    Returns
    -------
    history : dict of np.ndarray
        Same field names as the old persisted log (X, y, iteration,
        acq_value, length_scale, noise_level, pred_mean, pred_std,
        domain_mean_std) -- feeds directly into plot_convergence,
        plot_acquisition_decay, plot_uncertainty_shrinkage,
        plot_sample_trajectory, plot_step_distance, plot_bo_diagnostics
        without any changes to those functions.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    bounds_arr = np.asarray(bounds, dtype=float)
    d = bounds_arr.shape[0]
    gp_kwargs = gp_kwargs or {}

    if n_initial < 2:
        raise ValueError("n_initial must be >= 2 (fit_gp needs at least 2 points).")
    if n_initial > n:
        raise ValueError(f"n_initial ({n_initial}) exceeds the number of rows in X ({n}).")

    iteration = np.zeros(n, dtype=float)
    acq_value = np.full(n, np.nan)
    length_scale = np.full(n, np.nan)
    noise_level = np.full(n, np.nan)
    pred_mean = np.full(n, np.nan)
    pred_std = np.full(n, np.nan)
    domain_mean_std = np.full(n, np.nan)

    grids = np.meshgrid(*[np.linspace(0, 1, domain_grid_n) for _ in range(d)])
    grid = bounds_arr[:, 0] + np.column_stack([g.ravel() for g in grids]) * (bounds_arr[:, 1] - bounds_arr[:, 0])

    for i in range(n_initial, n):
        X_prev, y_prev = X[:i], y[:i]
        gp = fit_gp(X_prev, y_prev, bounds_arr, **gp_kwargs)

        x_i = X[i:i + 1]
        mu, sigma = gp.predict(x_i, return_std=True)
        pred_mean[i], pred_std[i] = mu[0], sigma[0]

        acq_fn, acq_kwargs = _acq_dispatch(acquisition, gp, y_prev, kappa, xi, maximize)
        acq_value[i] = float(acq_fn(x_i, gp, **acq_kwargs)[0])

        _, grid_sigma = gp.predict(grid, return_std=True)
        domain_mean_std[i] = float(grid_sigma.mean())

        length_scale[i], noise_level[i] = _extract_kernel_params(gp)
        iteration[i] = i - n_initial + 1

    return {
        "X": X,
        "y": y,
        "iteration": iteration,
        "acq_value": acq_value,
        "length_scale": length_scale,
        "noise_level": noise_level,
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "domain_mean_std": domain_mean_std,
    }


# ---------------------------------------------------------------------------
# y-scale: keep acquisition hyperparameters meaningful at any magnitude
# ---------------------------------------------------------------------------
#
# xi (PI/EI) and kappa (UCB) are absolute quantities in y-units, tuned by
# default assuming y is roughly O(1). If the true function's output happens
# to live at a very different scale (e.g. ~1e-16, as some of the capstone
# functions do), those defaults become either meaningless or completely
# dominant relative to the real signal.

def fit_y_scale(y, method="std"):
    """
    Choose a scale factor to divide y by before running BO, so that
    default hyperparameters (xi, kappa, noise_level)  stay meaningful 
    regardless of the true function's actual output magnitude.

    Parameters
    ----------
    y : np.ndarray
    method : {"std", "max_abs"}
        "std" (default): scale by the standard deviation of y.
        "max_abs": scale by the largest absolute value in y. Useful if
        y is nearly constant (std close to 0) but not itself close to 0.

    Returns
    -------
    y_scale : float
        Guaranteed > 0 (falls back to 1.0 if y is degenerate, e.g. all
        zeros, so dividing by it is always safe).
    """
    y = np.asarray(y, dtype=float).ravel()
    if method == "std":
        scale = float(np.std(y))
    elif method == "max_abs":
        scale = float(np.max(np.abs(y)))
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'std' or 'max_abs'.")
    return scale if scale > 0 else 1.0


def to_scaled_units(y, y_scale):
    """Divide y by the scale factor from fit_y_scale, before fitting/BO."""
    return np.asarray(y, dtype=float) / y_scale


def from_scaled_units(y_scaled, y_scale):
    """
    Multiply back by y_scale to recover real units.
    """
    return np.asarray(y_scaled, dtype=float) * y_scale


# ---------------------------------------------------------------------------
# Comparing xi values without spending real evaluations
# ---------------------------------------------------------------------------
#
# Real evaluations are expensive here (one per week), so trying several xi
# values "for real" isn't practical. This compares them cheaply instead:
# fit ONE GP on your current data and hold it fixed, then see where each
# candidate xi would send the search right now. Since the model is shared,
# any difference between rows is purely due to xi -- not incidental
# GP-refit noise. Only meaningful for "pi"/"ei"; xi has no effect on
# "ucb", "exploit", or "max_variance".

def compare_xi_proposals(
    X, y, bounds, xi_values, acquisition="pi", maximize=True,
    n_restarts=25, random_state=0, gp_kwargs=None,
):
    """
    For each candidate xi, optimise PI/EI (using one shared GP fit on
    the current data) and report where it would propose to search next.

    Parameters
    ----------
    X, y : observed data so far
    bounds : array-like, shape (D, 2)
    xi_values : list of float
        Candidates to compare, e.g. [0.0, 0.01, 0.05, 0.1].
    acquisition : {"pi", "ei"}
    maximize : bool
    n_restarts : int
        Multi-starts for optimising the acquisition function, per xi.
    random_state : int
        Used for both the shared GP fit and the acquisition optimiser's
        random starts -- fixed so xi is the only thing that varies
        between rows.
    gp_kwargs : dict, optional
        Forwarded to `fit_gp`.

    Returns
    -------
    rows : list of dict
        One dict per xi, with keys:
          xi, x_next, acq_value, pred_mean, pred_std,
          distance_from_incumbent
        `distance_from_incumbent` is how far x_next sits from the
        current best observed point -- a quick, single-number read on
        how exploratory that xi turned out to be (small = exploiting
        near the incumbent, large = chasing a different region).
    """
    if acquisition not in ("pi", "ei"):
        raise ValueError(
            "compare_xi_proposals only makes sense for 'pi' or 'ei' -- "
            "xi has no effect on other acquisition functions."
        )

    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    bounds_arr = np.asarray(bounds, dtype=float)
    d = bounds_arr.shape[0]
    gp_kwargs = gp_kwargs or {}

    gp = fit_gp(X, y, bounds_arr, random_state=random_state, **gp_kwargs)
    y_best = y.max() if maximize else y.min()
    incumbent = X[np.argmax(y)] if maximize else X[np.argmin(y)]

    rows = []
    for xi in xi_values:
        acq_kwargs = {"y_best": y_best, "xi": xi, "maximize": maximize}

        acq = _make_acq(acquisition, gp, **acq_kwargs)
        x_next, best_val = _maximize_acq(acq, bounds_arr, n_restarts, random_state)
        best_val = -best_val

        pred_mean, pred_std = gp.predict(x_next.reshape(1, -1), return_std=True)

        rows.append({
            "xi": xi,
            "x_next": x_next,
            "acq_value": float(-best_val),
            "pred_mean": float(pred_mean[0]),
            "pred_std": float(pred_std[0]),
            "distance_from_incumbent": float(np.linalg.norm(x_next - incumbent)),
        })

    return rows


def print_xi_comparison(rows):
    """Pretty-print the output of compare_xi_proposals as a plain table."""
    header = (
        f"{'xi':>8} | {'x_next':>24} | {'acq_value':>10} | "
        f"{'pred_mean':>10} | {'pred_std':>9} | {'dist_from_best':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        x_str = np.array2string(row["x_next"], precision=3, separator=",")
        print(
            f"{row['xi']:8.4g} | {x_str:>24} | {row['acq_value']:10.4f} | "
            f"{row['pred_mean']:10.4f} | {row['pred_std']:9.4f} | "
            f"{row['distance_from_incumbent']:15.4f}"
        )


# ---------------------------------------------------------------------------
# Comparing kappa values (UCB) without spending real evaluations
# ---------------------------------------------------------------------------
#
# Much as compare_xi_proposals, for UCB & kappa instead: fit ONE GP on
# the current data, hold it fixed, and see where each candidate kappa would
# send the search. kappa only affects "ucb" -- it has no effect on
# "max_variance", "exploit", "pi", or "ei".

def compare_kappa_proposals(
    X, y, bounds, kappa_values, maximize=True,
    n_restarts=25, random_state=0, gp_kwargs=None,
):
    """
    For each candidate kappa, optimise UCB (using one shared GP fit on
    the current data) and report where it would propose to search next.

    Parameters
    ----------
    X, y : observed data so far
    bounds : array-like, shape (D, 2)
    kappa_values : list of float
        Candidates to compare, e.g. [0.5, 1.0, 3.0, 5.0, 10.0]. Higher
        kappa weights the uncertainty term more heavily relative to the
        predicted mean, pushing UCB toward more exploration.
    maximize : bool
    n_restarts : int
        Multi-starts for optimising the acquisition function, per kappa.
    random_state : int
        Used for both the shared GP fit and the acquisition optimiser's
        random starts -- fixed so kappa is the only thing that varies
        between rows.
    gp_kwargs : dict, optional
        Forwarded to `fit_gp`.

    Returns
    -------
    rows : list of dict
        One dict per kappa, with keys:
          kappa, x_next, acq_value, pred_mean, pred_std,
          distance_from_incumbent
        Unlike PI/EI, UCB's acq_value isn't a bounded probability -- it's
        mu + kappa*sigma directly, so compare rows to EACH OTHER (does
        x_next move? does pred_std grow?) rather than reading acq_value
        in isolation.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    bounds_arr = np.asarray(bounds, dtype=float)
    d = bounds_arr.shape[0]
    gp_kwargs = gp_kwargs or {}

    gp = fit_gp(X, y, bounds_arr, random_state=random_state, **gp_kwargs)
    incumbent = X[np.argmax(y)] if maximize else X[np.argmin(y)]

    rows = []
    for kappa in kappa_values:
        acq_kwargs = {"kappa": kappa, "maximize": maximize}

        acq = _make_acq("ucb", gp, **acq_kwargs)
        x_next, best_val = _maximize_acq(acq, bounds_arr, n_restarts, random_state)
        best_val = -best_val

        pred_mean, pred_std = gp.predict(x_next.reshape(1, -1), return_std=True)

        rows.append({
            "kappa": kappa,
            "x_next": x_next,
            "acq_value": float(-best_val),
            "pred_mean": float(pred_mean[0]),
            "pred_std": float(pred_std[0]),
            "distance_from_incumbent": float(np.linalg.norm(x_next - incumbent)),
        })

    return rows


def print_kappa_comparison(rows):
    """Pretty-print the output of compare_kappa_proposals as a plain table."""
    header = (
        f"{'kappa':>8} | {'x_next':>24} | {'acq_value':>10} | "
        f"{'pred_mean':>10} | {'pred_std':>9} | {'dist_from_best':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        x_str = np.array2string(row["x_next"], precision=3, separator=",")
        print(
            f"{row['kappa']:8.4g} | {x_str:>24} | {row['acq_value']:10.4f} | "
            f"{row['pred_mean']:10.4f} | {row['pred_std']:9.4f} | "
            f"{row['distance_from_incumbent']:15.4f}"
        )


# ---------------------------------------------------------------------------
# Backtesting acquisition functions on known data (no new evaluations needed)
# ---------------------------------------------------------------------------

def backtest_acquisitions(
    X, y, bounds, configs, n_repeats=50, seed_frac=0.5, maximize=True,
    gp_kwargs=None, random_state=0,
):
    """
    Compare acquisition function configs using data we already have. 

    Splits (X, y) into a random "seed" subset (fits the GP)
    and a validation subset (true y known, hidden from the
    fit). For each config, scores every candidate with the seed-fitted
    GP, picks whichever scores highest -- the point that config *would
    have chosen* among the validation options -- and records how good that
    pick actually was relative to the best candidate available in that
    split.

    Parameters
    ----------
    X, y : all data collected so far. More points = more informative splits.
    bounds : array-like, shape (D, 2)
    configs : list of dict
        Acquisition setups to compare, e.g.:
          [{"name": "ucb_k1",  "acquisition": "ucb", "kappa": 1.0},
           {"name": "ucb_k5",  "acquisition": "ucb", "kappa": 5.0},
           {"name": "pi_xi01", "acquisition": "pi",  "xi": 0.01},
           {"name": "ei_xi01", "acquisition": "ei",  "xi": 0.01},
           {"name": "exploit", "acquisition": "exploit"}]
        "name" labels the config in results/plots; other keys are
        whatever that acquisition needs (kappa, xi) -- omit to use that
        function's own default.
    n_repeats : int
        Number of random seed/candidate splits to average over.
    seed_frac : float
        Fraction of points used as the seed (GP-fitting) set each
        repeat; the rest are held-out candidates.
    maximize : bool
    gp_kwargs : dict, optional
    random_state : int

    Returns
    -------
    results : dict
        {config_name: {"picked_y": array (n_repeats,),
                        "regret": array (n_repeats,)}}
        regret = best candidate y in that split minus the y this config
        picked (flipped if maximize=False) -- 0 means it picked the best
        option actually available in that split.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    n = len(y)
    bounds_arr = np.asarray(bounds, dtype=float)
    gp_kwargs = gp_kwargs or {}

    n_seed = max(2, int(round(n * seed_frac)))
    n_seed = min(n_seed, n - 1)
    if n_seed < 2 or n - n_seed < 1:
        raise ValueError(
            f"Not enough data to backtest: n={n}, seed_frac={seed_frac} gives "
            f"n_seed={n_seed}. Need at least 2 seed points and 1 candidate."
        )

    rng = np.random.default_rng(random_state)
    results = {cfg["name"]: {"picked_y": [], "regret": []} for cfg in configs}

    for _ in range(n_repeats):
        perm = rng.permutation(n)
        seed_idx, cand_idx = perm[:n_seed], perm[n_seed:]
        X_seed, y_seed = X[seed_idx], y[seed_idx]
        X_cand, y_cand = X[cand_idx], y[cand_idx]

        gp = fit_gp(X_seed, y_seed, bounds_arr, random_state=random_state, **gp_kwargs)
        best_cand_y = y_cand.max() if maximize else y_cand.min()

        for cfg in configs:
            acquisition = cfg["acquisition"]
            acq_fn = _ACQUISITIONS[acquisition]
            if acquisition == "ucb":
                acq_kwargs = {"kappa": cfg.get("kappa", 5.0), "maximize": maximize}
            elif acquisition == "exploit":
                acq_kwargs = {"maximize": maximize}
            elif acquisition in ("pi", "ei"):
                y_best_seed = y_seed.max() if maximize else y_seed.min()
                acq_kwargs = {"y_best": y_best_seed, "xi": cfg.get("xi", 0.01), "maximize": maximize}
            else:  # max_variance
                acq_kwargs = {}

            scores = acq_fn(X_cand, gp, **acq_kwargs)
            pick_idx = np.argmax(scores)
            picked_y = float(y_cand[pick_idx])
            regret = (best_cand_y - picked_y) if maximize else (picked_y - best_cand_y)

            results[cfg["name"]]["picked_y"].append(picked_y)
            results[cfg["name"]]["regret"].append(float(regret))

    for name in results:
        results[name]["picked_y"] = np.array(results[name]["picked_y"])
        results[name]["regret"] = np.array(results[name]["regret"])

    return results


def print_backtest_summary(results):
    """
    Pretty-print mean/median regret per config from backtest_acquisitions,
    sorted best (lowest mean regret) first.
    """
    rows = []
    for name, r in results.items():
        rows.append((name, r["regret"].mean(), float(np.median(r["regret"])), r["picked_y"].mean()))
    rows.sort(key=lambda row: row[1])

    header = f"{'config':>12} | {'mean regret':>12} | {'median regret':>14} | {'mean picked y':>14}"
    print(header)
    print("-" * len(header))
    for name, mean_r, med_r, mean_y in rows:
        print(f"{name:>12} | {mean_r:12.4g} | {med_r:14.4g} | {mean_y:14.4g}")


# ---------------------------------------------------------------------------
# Notebook output hygiene
# ---------------------------------------------------------------------------

_PINNED_MSG = re.compile(
    r"dimension (\d+) of parameter (\S+) is close to the specified "
    r"(lower|upper) bound (\S+)\."
)


def _summarise(w):
    """Compress one captured warning to a single readable line."""
    m = _PINNED_MSG.search(str(w.message))
    if m:
        dim, param, side, bound = m.groups()
        return f"{w.category.__name__}  {param} (dim {dim}) pinned at {side} bound {bound}"
    return f"{w.category.__name__}  {str(w.message).split('. ')[0]}"


@contextlib.contextmanager
def fitting(label):
    """Hold back warnings raised while fitting, then report them deduplicated.

    Every GP fit can raise a burst of optimiser warnings reporting a
    hyperparameter pinned at one of its bounds. Those are worth keeping -- a
    pinned length-scale means the GP considers that axis close to irrelevant,
    which is real evidence (see `get_length_scales`) -- but they go to stderr,
    so left alone they land in the middle of whatever a cell is printing and
    break tables up. A single `loo_predictions` call over a dozen points can
    emit dozens of near-identical lines.

    This context manager captures them for the duration of the block and then
    prints one line per *distinct* message with a count. Nothing is suppressed:
    the totals are reported in full, and the fit itself is unaffected -- only
    where the messages go changes. Silent if the block raised nothing.

    This code entirely written by Claude to make output readable. 

    Usage
    -----
        with fitting("leave-one-out over 3 candidate targets"):
            ...   # all the GP fitting
        ...       # then print freely; no warning can interrupt it

    Put every fit for a cell inside the block and do the printing after it,
    rather than interleaving fit/print/fit/print.

    Parameters
    ----------
    label : str
        Short description of what the block is fitting, shown in the report so
        it is obvious which block produced which burst.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    if not caught:
        return
    tally = Counter(_summarise(w) for w in caught)
    n = sum(tally.values())
    print(f"[fitting: {label}] {n} warning{'' if n == 1 else 's'} held back"
          + (f", {len(tally)} distinct" if len(tally) > 1 else "") + ":")
    for msg, count in tally.most_common():
        print(f"  {count:>4} x  {msg}")


# ---------------------------------------------------------------------------
# Weekly observation store (weekly_data/function_N/{inputs,outputs}.csv)
# ---------------------------------------------------------------------------
#
# Two flat CSVs per function, holding ONLY the collected observations -- the
# initial batch stays in its .npy files and is never touched.
#
#   inputs.csv   x0..x{D-1}, one row per point proposed, 6 dp
#   outputs.csv  y,          one row per result returned
#
# There is deliberately NO week column. Alignment is positional and the
# invariant is:
#
#     len(inputs) - len(outputs) in (0, 1)
#
# 0 means every proposal has a result. 1 means the last input row is this
# week's proposal, still awaiting its result ("pending").
#
# `save_proposal` REWRITES inputs.csv rather than appending: it writes the
# resulted rows plus the current proposal. Re-running a notebook any number of
# times therefore leaves exactly one row per week, so there is no way to
# double-record and no way for the two files to drift out of alignment.
#
# Row order is chronological and load-bearing: `compute_iteration_diagnostics`
# replays it, and `EXCLUDE_FROM_FIT` indexes into it positionally. Never
# reorder rows.

WEEKLY_ROOT = "weekly_data"


def _weekly_paths(function_n, root=WEEKLY_ROOT):
    d = os.path.join(root, f"function_{function_n}")
    return d, os.path.join(d, "inputs.csv"), os.path.join(d, "outputs.csv")


def _read_csv_rows(path, n_cols):
    """Read a headed numeric CSV into an (n, n_cols) float array. Missing -> empty."""
    if not os.path.exists(path):
        return np.empty((0, n_cols))
    rows = []
    with open(path, newline="") as fh:
        for rec in csv.reader(fh):
            if not rec or rec[0].lstrip().startswith("#"):
                continue
            try:
                rows.append([float(v) for v in rec[:n_cols]])
            except ValueError:
                continue          # header line
    return np.array(rows, dtype=float).reshape(-1, n_cols)


def load_collected(function_n, D, root=WEEKLY_ROOT, verbose=True):
    """Load a function's collected observations from its weekly CSVs.

    Returns
    -------
    new_X : (n, D)   inputs that HAVE a recorded result -- what the model sees
    new_y : (n,)     the matching results
    pending_X : (p, D) with p in {0, 1} -- proposed but not yet resulted

    Raises an exception if the two files are more than one row out of step, which means a
    week was skipped or `record_results.py` was not run.
    """
    _, ipath, opath = _weekly_paths(function_n, root)
    Xi = _read_csv_rows(ipath, D)
    yi = _read_csv_rows(opath, 1).ravel()
    gap = len(Xi) - len(yi)
    if gap not in (0, 1):
        raise ValueError(
            f"function {function_n}: inputs.csv has {len(Xi)} rows and "
            f"outputs.csv {len(yi)} -- expected a difference of 0 or 1. "
        )
    new_X, pending_X = Xi[:len(yi)], Xi[len(yi):]
    if verbose:
        print(f"weekly store: {len(new_X)} resulted observation(s)"
              + (f", 1 pending proposal {np.round(pending_X[0], 6)}" if gap else
                 ", none pending"))
        if gap:
            print("  NOTE the pending row will be REPLACED when this notebook saves its proposal")
    return new_X, yi, pending_X


def save_proposal(function_n, new_X, x_next, root=WEEKLY_ROOT, verbose=True):
    """Rewrite inputs.csv as the resulted rows plus `x_next`, at full precision.

    Rewrite, not append -- see the module note above. `new_X` must be the
    RESULTED rows (as returned by `load_collected`), not including any pending
    row, so the pending row is replaced rather than duplicated.
    """
    d, ipath, _ = _weekly_paths(function_n, root)
    os.makedirs(d, exist_ok=True)
    rows = np.vstack([np.atleast_2d(new_X), np.asarray(x_next, dtype=float).reshape(1, -1)])
    D = rows.shape[1]
    with open(ipath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{j}" for j in range(D)])
        for r in rows:
            w.writerow([repr(float(v)) for v in r])
    if verbose:
        print(f"wrote {ipath}: {len(rows)} row(s) "
              f"({len(rows) - 1} resulted + 1 proposal)")
        print("  proposal row: " + "-".join(repr(float(v)) for v in rows[-1]))
    return ipath
