"""Round-2 revision: rounding- and completeness-adjusted catalogue analyses.

Designs (all 11 candidate models, pooled sample and ten provinces):
  reference : M >= 2.5, gaps <= 1 s omitted                (as in the submitted revision)
  rounding  : M >= 2.5, gaps <= 1 s interval-censored        (ties: (0,1] s, one-second gaps: (0,2] s)
  complete  : time-varying completeness threshold Mc(t) from revision/out/completeness.csv
              (first window threshold with GOF >= 90), gaps <= 1 s interval-censored.
Events are filtered before differencing, so removing an event joins the adjacent gaps.
"""
import sys
sys.path.insert(0, 'revision')
from core import *
from scipy.special import ndtr, log_ndtr

COMP = pd.read_csv(O / 'completeness.csv')
WINDOWS = [(0, 1), (1, 7), (7, 30), (30, 365)]
MC = {w: float(COMP.query('day0==@w[0] and day1==@w[1] and GOF>=90').threshold.min()) for w in WINDOWS}
SHORT = 1.00000001 / 60


def data_tv(prov='All', varying=True):
    days = (ev.eventDate - start).dt.total_seconds() / 86400
    cut = np.full(len(ev), 2.5)
    if varying:
        for (a, b), m in MC.items():
            cut[(days >= a) & (days < b)] = m
    g = ev[(ev.eventDate >= start) & (ev.eventDate < end) & (ev.magnitude >= cut - 1e-9) & ev.analysisProvince.isin(term.province)]
    if prov != 'All':
        g = g[g.analysisProvince == prov]
    X, C = [], []
    for _, h in g.groupby('analysisProvince'):
        ts = h.eventDate.sort_values(); dt = ts.diff().dt.total_seconds().dropna().to_numpy() / 60
        X.extend(dt); C.append((end - ts.iloc[-1]).total_seconds() / 60)
    return np.array(X), np.array(C)


def competitor(x, c, m, interval):
    """Gamma, Weibull, lognormal and Prentice generalized gamma on the minute scale with the same observation rule."""
    short = x <= SHORT
    xe = x[~short]; hi = (x[short] + 1 / 60) if interval else np.array([])
    lx, lc, lh = np.log(xe), np.log(c), np.log(hi) if len(hi) else np.array([])
    def ll(q):
        if m == 'gamma':
            k, s = np.exp(q)
            a = (k - 1) * lx - xe / s - gammaln(k) - k * np.log(s)
            return a.sum() + np.log(np.maximum(gammaincc(k, c / s), 1e-300)).sum() + np.log(np.maximum(gammainc(k, hi / s), 1e-300)).sum()
        if m == 'weibull':
            k, s = np.exp(q)
            a = np.log(k / s) + (k - 1) * (lx - np.log(s)) - np.exp(k * (lx - np.log(s)))
            return a.sum() - np.exp(k * (lc - np.log(s))).sum() + np.log(np.maximum(-np.expm1(-np.exp(k * (lh - np.log(s)))), 1e-300)).sum()
        if m == 'lognormal':
            mu, ls = q; v = np.exp(ls)
            a = -.5 * ((lx - mu) / v) ** 2 - lx - ls - .5 * np.log(2 * np.pi)
            return a.sum() + log_ndtr(-(lc - mu) / v).sum() + log_ndtr((lh - mu) / v).sum()
        if m == 'ggamma':
            mu, ls, qq = q; s = np.exp(ls)
            if abs(qq) < 1e-5:
                return ll_ln([mu, ls])
            k = qq ** -2; y = (lx - mu) / s; yc = (lc - mu) / s; yh = (lh - mu) / s
            cp = k * np.log(k) - gammaln(k) - k + np.log(abs(qq)) if k < 1e5 else -.5 * np.log(2 * np.pi) - 1 / (12 * k)
            v = qq * y
            logd = cp - ls - lx + k * (v - np.expm1(v))
            wc = k * np.exp(qq * yc); wh = k * np.exp(qq * yh)
            sf = gammaincc(k, wc) if qq > 0 else gammainc(k, wc)
            cf = gammainc(k, wh) if qq > 0 else gammaincc(k, wh)
            return logd.sum() + np.log(np.maximum(sf, 1e-300)).sum() + np.log(np.maximum(cf, 1e-300)).sum()
    def ll_ln(q):
        mu, ls = q; v = np.exp(ls)
        return (-.5 * ((lx - mu) / v) ** 2 - lx - ls - .5 * np.log(2 * np.pi)).sum() + log_ndtr(-(lc - mu) / v).sum() + log_ndtr((lh - mu) / v).sum()
    obj = lambda q: (lambda v: 1e50 if not np.isfinite(v) else -v)(ll(q))
    if m in ('gamma', 'weibull'):
        starts = [[a, np.log(np.median(xe))] for a in (-2,-1,-.5,0,1)]
        res = [minimize(obj, s0, method='L-BFGS-B', bounds=[(-7, 12)] * 2, options={'ftol': 1e-13}) for s0 in starts]
        res += [minimize(obj, r.x, method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-9, 'maxiter': 4000}) for r in res[:1]]
    elif m == 'lognormal':
        res = [minimize(obj, [lx.mean(), np.log(lx.std())], method='Nelder-Mead', options={'xatol': 1e-9, 'fatol': 1e-9})]
    else:
        res = [minimize(obj, [lx.mean(), np.log(lx.std()), a], method='Nelder-Mead', options={'maxiter': 3000, 'xatol': 1e-8, 'fatol': 1e-8}) for a in (-4,-2,-1,-.5,-.2,.1,.5,1,2)]
    r = min(res, key=lambda z: z.fun)
    return -r.fun, len(r.x)


def task(job):
    prov, design, m = job
    if design == 'reference':
        x, c = data(prov); interval = False
    elif design == 'rounding':
        x, c = data(prov); interval = True
    else:
        x, c = data_tv(prov); interval = True
    n = int(sum(x > SHORT) + len(c) + (sum(x <= SHORT) if interval else 0))
    if m in ids:
        f = obs(x, c, m, 1, interval, fast=False)
        res, _ = fit(f, m, initial(m, prov))
        # extra starts for robustness
        extra = [minimize(lambda q: (lambda v: 1e50 if not np.isfinite(v) else -v)(f(q)), res.x + np.random.default_rng(i).normal(0, .3, len(res.x)),
                          method='L-BFGS-B', bounds=[bounds[j] for j in ids[m]], options={'ftol': 1e-12, 'gtol': 1e-5, 'maxiter': 500}) for i in range(3)]
        res = min([res] + extra, key=lambda z: z.fun)
        ll, p = -res.fun, len(res.x); nat = natural(res.x, m)
        endpoint = nat[2] * nat[3]; tau = nat[4]
    else:
        ll, p = competitor(x, c, m, interval); endpoint = tau = np.nan
    return dict(province=prov, design=design, model=m, n=n, n_exact=int(sum(x > SHORT)), n_short=int(sum(x <= SHORT)) if interval else 0,
                loglik=ll, p=p, BIC=-2 * ll + p * np.log(n), endpoint=endpoint, tau=tau)



STX=dict(ELB=[[1.3,0,0],[1.5,0,-1],[1.8,1,-2],[2,2,-3],[1.9,-2,-2],[2.1,0,-3],[1,-1,1],[1.6,2,-1]],EB=[[1.3,0],[1.6,-1],[2,-2],[2.1,-3],[1,1]])
def ext(job):
    prov,design,m=job
    if design=='complete': x,c=data_tv(prov)
    else: x,c=data(prov)
    itv=design!='reference'; n=int(sum(x>SHORT)+len(c)+(sum(x<=SHORT) if itv else 0))
    if m in('ELB','EB'):
        g=obs(x,c,m,1,itv,fast=False); h=lambda q:(lambda v:1e50 if not np.isfinite(v) else -v)(g(q))
        r=min([minimize(h,s0,method='L-BFGS-B',bounds=[bounds[j] for j in ids[m]],options={'ftol':1e-12,'gtol':1e-5,'maxiter':500}) for s0 in STX[m]],key=lambda z:z.fun); ll,p=-r.fun,len(r.x); at=str(np.round(r.x,3))
    else: ll,p=competitor(x,c,m,itv); at=''
    return dict(series=prov,design=design,model=m,n=n,loglik=ll,p=p,BIC=-2*ll+p*np.log(n),at=at)
if __name__=='__main__':
    J=[(p,d,m) for d in('reference','rounding','complete') for p in['All',*term.province] for m in('ELB','EB','gamma','weibull','lognormal','ggamma')]
    with Pool(2) as pool: pd.DataFrame(pool.map(ext,J,chunksize=2)).to_csv(O/'external_models.csv',index=False)
