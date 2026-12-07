"""
Trust region and partition check for capstone BO project.

Ideas adapted from Sazanovich et al. (JetBrains Research), "Solving
Black-Box Optimization Challenge via Learning Search Space Partition for Local
Bayesian Optimization"

The paper had 128 evaluations in batches of 8. This module is written for one
evaluation per week, so:

- the trust region is stateless because we have one eval per week `TrustRegion.from_history` 
- the partition is a check
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


# ---------------------------------------------------------------------------
# Trust region
# ---------------------------------------------------------------------------

class TrustRegion:
    """
    A TuRBO-style trust region: a box centred on the incumbent whose side
    length grows after successes and shrinks after failures.

    The box is stretched per axis by the GP's ARD length-scales (normalised to
    a geometric mean of 1), so it is longer along axes the GP considers smooth
    and shorter along sensitive ones. The volume is the same as an unstretched
    box of side `length`.
    """

    def __init__(self, length_init=0.8, length_min=0.5 ** 7, length_max=1.6,
                 success_tolerance=1, failure_tolerance=2, improvement_tol=1e-3,
                 decay_start=0.5, decay=0.8):
        self.length = float(length_init)
        self.length_min = float(length_min)
        self.length_max = float(length_max)
        self.success_tolerance = int(success_tolerance)
        self.failure_tolerance = int(failure_tolerance)
        self.improvement_tol = float(improvement_tol)
        self.decay_start = decay_start
        self.decay = float(decay)
        self.n_success = 0
        self.n_failure = 0
        self.log = []

    @property
    def collapsed(self):
        return self.length < self.length_min

    def update(self, y_new, y_best, budget_fraction=None, maximize=True):
        """
        Record one result and resize the box.

        y_new : the result just received
        y_best : the best result BEFORE this one
        budget_fraction : fraction of the total budget used after this result
            (e.g. week / total_weeks). Needed only for the decay.

        Returns "success" or "failure".
        """
        gain = (y_new - y_best) if maximize else (y_best - y_new)
        success = gain > self.improvement_tol * abs(y_best)

        if success:
            self.n_success += 1
            self.n_failure = 0
        else:
            self.n_failure += 1
            self.n_success = 0

        old = self.length
        if self.n_success >= self.success_tolerance:
            self.length = min(2.0 * self.length, self.length_max)
            self.n_success = 0
        elif self.n_failure >= self.failure_tolerance:
            self.length /= 2.0
            self.n_failure = 0

        decayed = (self.decay_start is not None and budget_fraction is not None
                   and budget_fraction > self.decay_start)
        if decayed:
            self.length *= self.decay

        outcome = "success" if success else "failure"
        self.log.append({"y": float(y_new), "best_before": float(y_best),
                         "outcome": outcome, "length_before": old,
                         "length_after": self.length, "decayed": decayed})
        return outcome

    @classmethod
    def from_history(cls, y_before, y_collected, total_budget=None,
                     maximize=True, **kwargs):
        """
        Rebuild the trust region by replaying collected results in order.

        y_before : results available before the first collected point
            (normally the initial data) -- used only for the starting best.
        y_collected : the collected results, oldest first.
        total_budget : total number of collected evaluations you will get
            (e.g. weeks). Needed only for the decay.
        """
        tr = cls(**kwargs)
        y_before = np.asarray(y_before, dtype=float).ravel()
        best = y_before.max() if maximize else y_before.min()
        for i, y_new in enumerate(np.asarray(y_collected, dtype=float).ravel()):
            frac = None if total_budget is None else (i + 1) / total_budget
            tr.update(y_new, best, budget_fraction=frac, maximize=maximize)
            best = max(best, y_new) if maximize else min(best, y_new)
        return tr

    def bounds(self, center, length_scales=None, domain=None):
        """
        The trust-region box around `center`, clipped to the domain.

        center : the incumbent (or whatever point the box is centred on).
        length_scales : the GP's ARD length-scales, one per axis. None gives a
            plain cube of side `length`.
        domain : (D, 2) array of hard limits. Default is the unit cube.

        Returns an array of shape (D, 2), the same layout as `initial_bounds`.
        """
        center = np.asarray(center, dtype=float).ravel()
        D = len(center)
        if length_scales is None:
            weights = np.ones(D)
        else:
            ls = np.asarray(length_scales, dtype=float).ravel()
            weights = ls / np.exp(np.mean(np.log(ls)))
        half = 0.5 * self.length * weights
        if domain is None:
            domain = np.tile([0.0, 1.0], (D, 1))
        domain = np.asarray(domain, dtype=float)
        lo = np.maximum(center - half, domain[:, 0])
        hi = np.minimum(center + half, domain[:, 1])
        return np.column_stack([lo, hi])

    def summary(self):
        """One line per replayed result, for printing in a notebook."""
        lines = []
        for i, r in enumerate(self.log, 1):
            lines.append(f"  {i:>2}: y={r['y']:+.4g} vs best {r['best_before']:+.4g}"
                         f"  {r['outcome']:<7s} length {r['length_before']:.3f}"
                         f" -> {r['length_after']:.3f}"
                         + ("  (decayed)" if r["decayed"] else ""))
        lines.append(f"  current length {self.length:.4f}"
                     + ("  ** COLLAPSED -- below length_min **" if self.collapsed else ""))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Partition check
# ---------------------------------------------------------------------------

def _good_bad_split(y, maximize, random_state):
    """KMeans with k=2 on y. Returns a boolean mask, True for the better cluster."""
    km = KMeans(n_clusters=2, n_init=10, random_state=random_state)
    labels = km.fit_predict(np.asarray(y, dtype=float).reshape(-1, 1))
    means = [y[labels == k].mean() for k in (0, 1)]
    good = int(np.argmax(means)) if maximize else int(np.argmin(means))
    return labels == good


def _classifier(kind, C, n_neighbors):
    if kind == "svm":
        return SVC(kernel="rbf", C=C, gamma="scale")
    if kind == "knn":
        return KNeighborsClassifier(n_neighbors=n_neighbors)
    raise ValueError(f"Unknown classifier '{kind}'. Choose 'svm' or 'knn'.")


def partition_check(X, y, points=None, classifier="svm", C=1.0, n_neighbors=3,
                    depth=1, min_good=3, maximize=True, random_state=0):
    """
    Learn a good region of the input space and say whether given points lie
    in it.

    At each level, KMeans (k=2) splits the observations into a good and a bad
    cluster by y, then a classifier learns that boundary in X. With depth > 1
    the split is repeated on the good side only, as in the paper, stopping
    early once the good cluster would have fewer than `min_good` points.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    points = points or {}
    names = list(points)
    P = np.array([np.asarray(points[k], dtype=float).ravel() for k in names]) if names else None

    idx = np.arange(len(y))
    p_alive = np.ones(len(names), dtype=bool)
    levels = []

    for level in range(depth):
        Xl, yl = X[idx], y[idx]
        good = _good_bad_split(yl, maximize, random_state)
        if good.sum() < min_good or (~good).sum() < 2:
            break

        clf = _classifier(classifier, C, n_neighbors)
        loo = cross_val_predict(_classifier(classifier, C, n_neighbors),
                                Xl, good, cv=LeaveOneOut())
        clf.fit(Xl, good)

        level_info = {
            "level": level + 1,
            "n": len(yl),
            "n_good": int(good.sum()),
            "good_mean_y": float(yl[good].mean()),
            "bad_mean_y": float(yl[~good].mean()),
            "threshold_y": float(yl[good].min() if maximize else yl[good].max()),
            "loo_accuracy": float((loo == good).mean()),
            "majority_rate": float(max(good.mean(), 1 - good.mean())),
        }
        if names:
            pred = clf.predict(P).astype(bool)
            level_info["points_in_good"] = dict(zip(names, pred.tolist()))
            p_alive &= pred
        levels.append(level_info)
        idx = idx[good]

    good_mask = np.zeros(len(y), dtype=bool)
    good_mask[idx] = True
    # No usable split means no verdict, not "everything is good".
    in_good = dict(zip(names, p_alive.tolist() if levels else [None] * len(names)))
    return {"levels": levels, "in_good": in_good, "good_mask": good_mask}


def print_partition_check(result):
    """Readable summary of `partition_check`'s result."""
    if not result["levels"]:
        print("  no usable split (too few points on one side -- a skewed y often"
              " causes this; try passing ranks)")
        return
    for lv in result["levels"]:
        flag = ("" if lv["loo_accuracy"] > lv["majority_rate"]
                else "  ** no better than always guessing the majority -- ignore **")
        print(f"  level {lv['level']}: {lv['n_good']}/{lv['n']} good"
              f" (y >= {lv['threshold_y']:.4g}, mean {lv['good_mean_y']:.4g}"
              f" vs {lv['bad_mean_y']:.4g})"
              f" | LOO accuracy {lv['loo_accuracy']:.0%}"
              f" vs majority {lv['majority_rate']:.0%}{flag}")
        for name, ok in lv.get("points_in_good", {}).items():
            print(f"      {name:<12s} {'good' if ok else 'BAD'}")
    if result["in_good"]:
        print("  innermost good region contains:",
              ", ".join(k for k, v in result["in_good"].items() if v) or "none of the points")
