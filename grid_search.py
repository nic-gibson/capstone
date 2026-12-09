# Exhaustive 2D grid search and a 3D surface plot (using the current surrogate)
# Just a better visualisation for functions 1 and 2. 
# Will consider adding grid search for 3D functions


import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import maximum_filter

#     Evaluate the GP on a grid with various kappa values. Find the maximum.
#    Returns a dictionary that can be plotted. 
def grid_search(gp, bounds=None, n=501, kappas=(1.0, 2.0, 3.0), batch=100_000):
    """

    """
    bounds = np.array([[0.0, 1.0], [0.0, 1.0]]) if bounds is None else np.asarray(bounds, float)
    assert bounds.shape == (2, 2), "grid_search is for 2D functions only"

    g0 = np.linspace(bounds[0, 0], bounds[0, 1], n)
    g1 = np.linspace(bounds[1, 0], bounds[1, 1], n)
    G = np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)

    mu = np.empty(len(G))
    sd = np.empty(len(G))
    for i in range(0, len(G), batch):
        mu[i:i + batch], sd[i:i + batch] = gp.predict(G[i:i + batch], return_std=True)

    scores = {"posterior mean": mu}
    for k in kappas:
        scores[f"ucb kappa={k:g}"] = mu + k * sd
    scores["max sigma"] = sd

    # `ties` counts grid pointsclose to the maximum. More than a few
    # means the score is flat along some axis (e.g. a pinned length-scale)
    argmax, ties = {}, {}
    for name, s in scores.items():
        i = int(np.argmax(s))
        argmax[name] = (G[i], float(mu[i]), float(sd[i]))
        ties[name] = int(np.sum(s >= s[i] - 1e-9 * max(1.0, abs(s[i]))))

    return {"g0": g0, "g1": g1, "mu": mu.reshape(n, n), "sd": sd.reshape(n, n),
            "bounds": bounds, "kappas": tuple(kappas), "argmax": argmax, "ties": ties}


# Local maxima of the mean on the grid, best first: [(x, mu, sd)].
def local_maxima(res, size=21, top=6):
    M, S = res["mu"], res["sd"]
    peaks = np.argwhere(M == maximum_filter(M, size=size, mode="nearest"))
    out = [(np.array([res["g0"][c], res["g1"][r]]), float(M[r, c]), float(S[r, c]))
           for r, c in peaks]
    return sorted(out, key=lambda t: -t[1])[:top]

# Print the grid argmaxes and how much of the box beats the incumbent.
def print_grid_search(res, y_best, incumbent=None, proposal=None):
    n = len(res["g0"])
    print(f"grid {n} x {n} over x0 {np.round(res['bounds'][0], 4)},"
          f" x1 {np.round(res['bounds'][1], 4)}"
          f"  (spacing {np.diff(res['g0'][:2])[0]:.4g} / {np.diff(res['g1'][:2])[0]:.4g})")
    print(f"\n{'criterion':>16} {'grid argmax':>20} {'mu':>10} {'sd':>9}"
          + (f" {'d(incumbent)':>13}" if incumbent is not None else ""))
    for name, (x, m, s) in res["argmax"].items():
        line = f"{name:>16} {str(np.round(x, 4)):>20} {m:>+10.4g} {s:>9.4g}"
        if incumbent is not None:
            line += f" {np.linalg.norm(x - incumbent):>13.4f}"
        if res["ties"][name] > 1:
            line += f"   <- {res['ties'][name]} grid points tie: flat, argmax arbitrary"
        print(line)

    print(f"\nshare of the box where mu > y_best ({y_best:.4g}):"
          f" {100 * (res['mu'] > y_best).mean():.3f}%")
    for k in res["kappas"]:
        print(f"share where mu + {k:g}*sd > y_best: "
              f"{100 * (res['mu'] + k * res['sd'] > y_best).mean():.3f}%")

    peaks = local_maxima(res)
    print(f"\nlocal maxima of the posterior mean ({len(peaks)} shown):")
    for x, m, s in peaks:
        print(f"  {np.round(x, 4)}  mu={m:+.4g}  sd={s:.4g}")

    if proposal is not None:
        proposal = np.asarray(proposal, float).ravel()
        x, _, _ = min(res["argmax"].values(), key=lambda t: np.linalg.norm(t[0] - proposal))
        name = next(k for k, v in res["argmax"].items() if v[0] is x)
        print(f"\nproposal {np.round(proposal, 6)} is {np.linalg.norm(x - proposal):.4f}"
              f" from the grid argmax of '{name}' (grid spacing"
              f" {np.diff(res['g0'][:2])[0]:.4g}).")

# 3D surface of the posterior mean with the observations on it.
# Left panel: the whole grid. Right panel (if `zoom`): +/- `zoom` around the
# best observation, where the surface is usually too small to read on the
# left.
def plot_grid_3d(res, X, target, signs=None, proposal=None, zoom=0.07,
                 z_label="posterior mean", zoom_transform=None, zoom_label=None,
                 title=None):
    X = np.asarray(X, float)
    target = np.asarray(target, float)
    signs = np.ones(len(target)) if signs is None else np.asarray(signs)
    best = X[int(np.argmax(target))]
    ink, red = "#333333", "#d6455d"
    A, B = np.meshgrid(res["g0"], res["g1"])

    def draw(ax, A, B, Z, pts_mask, f):
        ax.plot_surface(A, B, f(Z), cmap="Blues", alpha=0.75, linewidth=0,
                        rstride=1, cstride=1)
        for s, mk, fc, lab in ((1, "o", "#ffffff", "observation"),
                               (-1, "v", red, "observation, y < 0")):
            k = pts_mask & ((signs < 0) == (s < 0))
            if k.any():
                ax.scatter(X[k, 0], X[k, 1], f(target[k]), marker=mk, s=50, c=fc,
                           edgecolors=ink, linewidths=1, depthshade=False, label=lab)
        if proposal is not None:
            p = np.asarray(proposal, float).ravel()
            m = res["mu"][np.abs(res["g1"] - p[1]).argmin(), np.abs(res["g0"] - p[0]).argmin()]
            ax.scatter([p[0]], [p[1]], [f(m)], marker="*", s=180, c="#ffffff",
                       edgecolors=red, linewidths=1.4, depthshade=False, label="proposal")
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
        ax.view_init(elev=25, azim=-60)

    ident = lambda v: v
    n_panels = 2 if zoom else 1
    fig = plt.figure(figsize=(7.5 * n_panels, 6.5))

    ax = fig.add_subplot(1, n_panels, 1, projection="3d")
    step = max(1, len(res["g0"]) // 120)   # thin the mesh for rendering only
    draw(ax, A[::step, ::step], B[::step, ::step], res["mu"][::step, ::step],
         np.ones(len(X), bool), ident)
    ax.set_zlabel(z_label)
    ax.set_title("whole grid", loc="left", color=ink)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    if zoom:
        f = zoom_transform or ident
        c = (np.abs(res["g0"] - best[0]) <= zoom)
        r = (np.abs(res["g1"] - best[1]) <= zoom)
        ax = fig.add_subplot(1, 2, 2, projection="3d")
        draw(ax, A[np.ix_(r, c)], B[np.ix_(r, c)], res["mu"][np.ix_(r, c)],
             np.all(np.abs(X - best) <= zoom, axis=1), f)
        ax.set_zlabel(zoom_label or z_label)
        ax.set_title(f"zoom +/-{zoom:g} around the best observation", loc="left", color=ink)

    fig.suptitle(title or "Grid search: GP posterior mean (surface) and observations",
                 x=0.04, ha="left", color=ink)
    fig.tight_layout()
    return fig
