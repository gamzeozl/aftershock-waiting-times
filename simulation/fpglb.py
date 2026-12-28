"""Core routines for the FPGLB simulation studies (revision, round 2).

Working coordinates: w = (log sigma, logit delta, log kappa, log(nu-1), log tau),
with sigma = alpha^(-1/nu).  X = exp(sigma * Z^(1/nu)), Z | B=b ~ Gamma(kappa + b tau, 1).
Observations are x > 1; a right-censored observation at c contributes S(c).
"""
import numpy as np
from scipy import special, optimize

LO = np.array([-4.0, -9.0, -4.0, -6.0, -7.0])
HI = np.array([5.0, 9.0, 3.5, 3.0, 3.5])


def natural(w):
    w = np.asarray(w, float)
    return dict(sigma=np.exp(w[..., 0]), delta=special.expit(w[..., 1]),
                kappa=np.exp(w[..., 2]), nu=1.0 + np.exp(w[..., 3]), tau=np.exp(w[..., 4]))


def working(sigma, delta, kappa, nu, tau):
    return np.array([np.log(sigma), special.logit(delta), np.log(kappa), np.log(nu - 1.0), np.log(tau)])


def alpha_to_sigma(alpha, nu):
    return alpha ** (-1.0 / nu)


def simulate(rng, n, sigma, delta, kappa, nu, tau, cens_point=None):
    b = rng.random(n) < delta
    z = rng.gamma(kappa + b * tau, 1.0)
    x = np.exp(sigma * z ** (1.0 / nu))
    if cens_point is None:
        return x, np.zeros(n, bool)
    c = x > cens_point
    return np.where(c, cens_point, x), c


def quantile(p, sigma, delta, kappa, nu, tau):
    """x-quantile via bisection on log z."""
    p = np.atleast_1d(p).astype(float)
    lo = np.full(p.shape, -700.0); hi = np.full(p.shape, np.log(5000.0))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        z = np.exp(mid)
        G = (1 - delta) * special.gammainc(kappa, z) + delta * special.gammainc(kappa + tau, z)
        lo = np.where(G < p, mid, lo); hi = np.where(G < p, hi, mid)
    z = np.exp(0.5 * (lo + hi))
    return np.exp(sigma * z ** (1.0 / nu))


def cdf(x, sigma, delta, kappa, nu, tau):
    z = (np.log(x) / sigma) ** nu
    return (1 - delta) * special.gammainc(kappa, z) + delta * special.gammainc(kappa + tau, z)


def loglik_many(W, x, cens):
    """Log-likelihood for many parameter vectors W (m x 5) and one data set."""
    W = np.atleast_2d(W)
    th = natural(W)
    s, d, k, nu, t = (th[a][:, None] for a in ("sigma", "delta", "kappa", "nu", "tau"))
    ex = ~cens
    out = np.zeros(W.shape[0])
    if ex.any():
        lx = np.log(x[ex])[None, :]
        y = np.log(lx)                       # log(log x)
        lz = nu * (y - np.log(s))            # log z
        z = np.exp(lz)
        l0 = np.log1p(-d) + (k - 1) * lz - z - special.gammaln(k)
        l1 = np.log(d) + (k + t - 1) * lz - z - special.gammaln(k + t)
        lf = np.logaddexp(l0, l1) + np.log(nu) + lz - lx - y
        out += lf.sum(1)
    if cens.any():
        zc = (np.log(np.log(x[cens]))[None, :] - np.log(s)) * nu
        zc = np.exp(zc)
        S = (1 - d) * special.gammaincc(k, zc) + d * special.gammaincc(k + t, zc)
        out += np.log(np.maximum(S, 1e-300)).sum(1)
    out[~np.isfinite(out)] = -np.inf
    return out


def _expand(wfree, free, fixed):
    w = fixed.copy(); w[free] = wfree
    return w


def negll(wfree, x, cens, free, fixed):
    v = loglik_many(_expand(wfree, free, fixed)[None, :], x, cens)[0]
    return 1e12 if not np.isfinite(v) else -v


def num_grad(f, w, h=1e-5):
    g = np.zeros_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w); e[i] = h
        g[i] = (f(w + e) - f(w - e)) / (2 * h)
    return g


def num_hess(f, w, h=1e-4):
    k = len(w); H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ej = np.zeros(k); ei[i] = h; ej[j] = h
            H[i, j] = H[j, i] = (f(w + ei + ej) - f(w + ei - ej) - f(w - ei + ej) + f(w - ei - ej)) / (4 * h * h)
    return H


def fit(x, cens, model, rng, nstart=8):
    """Multi-start L-BFGS-B.  model in {'FPGLB','PGLB'}.  Starts never use the truth."""
    fixed = np.zeros(5)
    free = np.ones(5, bool)
    if model == "PGLB":
        free[4] = False; fixed[4] = 0.0          # tau = 1
    lo, hi = LO[free], HI[free]
    # data-driven start for log sigma: sigma ~ median(log x) / median(Z)^(1/nu)
    ls0 = np.log(np.median(np.log(x)) / 1.2)
    starts = []
    base = np.array([ls0, 0.0, 0.0, 0.0, 0.0])[free]
    starts.append(base)
    for _ in range(nstart - 1):
        s = base + rng.normal(0, [0.5, 1.5, 0.7, 0.7, 1.0][: free.sum()] if free.sum() == 5 else [0.5, 1.5, 0.7, 0.7])
        starts.append(np.clip(s, lo + 0.1, hi - 0.1))
    f = lambda w: negll(w, x, cens, free, fixed)
    best = None; vals = []
    for s0 in starts:
        try:
            r = optimize.minimize(f, s0, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                                  options=dict(maxiter=2000, ftol=1e-13, gtol=1e-8, maxls=50))
        except Exception:
            continue
        vals.append(-r.fun)
        if best is None or r.fun < best.fun:
            best = r
    w = best.x
    g = num_grad(f, w)
    dist = np.minimum(w - lo, hi - w).min()
    strict = bool(best.success and np.all(np.isfinite(w)) and np.abs(g).max() < 0.005 and dist > 1e-5)
    return dict(w=_expand(w, free, fixed), wfree=w, ll=-best.fun, strict=strict, success=bool(best.success),
                maxscore=float(np.abs(g).max()), bounddist=float(dist), free=free, fixed=fixed,
                spread=float(max(vals) - np.sort(vals)[-2]) if len(vals) > 1 else 0.0)


def wald(x, cens, res, z=1.959964):
    """Wald intervals for natural parameters via the delta method from working coordinates."""
    free, fixed = res["free"], res["fixed"]
    f = lambda w: negll(w, x, cens, free, fixed)
    H = num_hess(f, res["wfree"])
    try:
        ev = np.linalg.eigvalsh(H)
        if ev.min() <= 0 or ev.max() / ev.min() > 1e9:
            return None
        V = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    w = res["w"]; se_w = np.sqrt(np.diag(V))
    th = natural(w)
    # derivatives of natural params wrt their own working coordinate
    d = dict(sigma=th["sigma"], delta=th["delta"] * (1 - th["delta"]), kappa=th["kappa"],
             nu=th["nu"] - 1, tau=th["tau"])
    out = {}
    idx = [i for i in range(5) if free[i]]
    names = ["sigma", "delta", "kappa", "nu", "tau"]
    for j, i in enumerate(idx):
        nm = names[i]; se = abs(d[nm]) * se_w[j]
        out[nm] = (th[nm] - z * se, th[nm] + z * se)
    return out


def sobol_posterior(x, cens, prior_mean, prior_sd, rng, m0=15, mmax=19, ess_min=120, nscr=4):
    """Posterior summaries by scrambled-Sobol importance sampling from the prior.

    Returns mean and equal-tailed 95% interval for each natural parameter, averaged over
    nscr independent scrambles, and the minimum weight ESS over scrambles."""
    from scipy.stats import qmc, norm
    names = ["sigma", "delta", "kappa", "nu", "tau"]
    res = {nm: [] for nm in names}; esss = []
    for k in range(nscr):
        m = m0
        while True:
            eng = qmc.Sobol(d=5, scramble=True, seed=rng.integers(2**63))
            u = eng.random_base2(m)
            W = prior_mean + prior_sd * norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
            ll = np.concatenate([loglik_many(W[i:i + 8192], x, cens) for i in range(0, len(W), 8192)])
            lw = ll - ll.max(); wt = np.exp(lw); wt /= wt.sum()
            ess = 1.0 / np.sum(wt ** 2)
            if ess >= ess_min or m >= mmax:
                break
            m += 1
        esss.append(ess)
        th = natural(W)
        for nm in names:
            v = th[nm]; o = np.argsort(v); cw = np.cumsum(wt[o])
            lo = v[o][np.searchsorted(cw, 0.025)]; hi = v[o][min(np.searchsorted(cw, 0.975), len(v) - 1)]
            res[nm].append((np.sum(wt * v), lo, hi))
    out = {nm: tuple(np.mean(np.array(res[nm]), 0)) for nm in names}
    return out, float(min(esss))
