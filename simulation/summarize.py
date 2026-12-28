import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, numpy as np, sys
from collections import defaultdict

def small():
    R = json.load(open(os.path.join(HERE,'small_results.json')))
    TR = {'PGLB': (0.06, 0.50, 1.10, 2.40, 1.0), 'FPGLB': (0.05, 0.55, 0.75, 2.60, 2.50)}
    g = defaultdict(list)
    for r in R: g[(r['model'], r['n'], r['cens'])].append(r)
    rows = []
    for (m, n, c), L in sorted(g.items(), key=lambda kv: (kv[0][0] != 'FPGLB', kv[0][1], kv[0][2])):
        a, d, k, nu, t = TR[m]; s0 = a ** (-1 / nu)
        st = np.array([r['strict'] for r in L]); B = len(L)
        sig = np.array([r['sigma'] for r in L]); dl = np.array([r['delta'] for r in L])
        p = st.mean(); se_p = np.sqrt(p * (1 - p) / B)
        rr = np.sqrt(np.mean((sig / s0 - 1) ** 2)) * 100
        rmse_d = np.sqrt(np.mean((dl - d) ** 2))
        Dm = np.mean([r['D'] for r in L if r['strict']])
        # bootstrap MC SE for RRMSE
        rng = np.random.default_rng(0)
        bs = [np.sqrt(np.mean((sig[i] / s0 - 1) ** 2)) * 100 for i in (rng.integers(0, B, B) for _ in range(400))]
        rows.append(dict(model=m, n=n, cens=int(c * 100), B=B, strict=100 * p, se=100 * se_p, rrmse=rr, rrmse_se=np.std(bs),
                         rmse_d=rmse_d, D=Dm, bound=np.mean([r['bounddist'] <= 1e-5 for r in L]) * 100))
    return rows

def bayes():
    J = json.load(open(os.path.join(HERE,'bayes_results.json')))
    TR = J['truth']; res = J['results']
    ml = {(r['cens'], r['rep']): r for r in res if r['design'] == 'A'}
    g = defaultdict(list)
    for r in res: g[(r['design'], r['cens'])].append(r)
    rows = []
    for (des, c), L in sorted(g.items()):
        th = TR['B' if des == 'B' else 'A']
        for p in ['delta', 'kappa', 'nu', 'sigma', 'tau']:
            tv = th[p]
            src = [ml[(c, r['rep'])] if des == 'C' else r for r in L]
            mlv = np.array([s['ml'][p] for s in src])
            usable = [s for s in src if s['wald'] is not None]
            wc = np.mean([s['wald'][p][0] <= tv <= s['wald'][p][1] for s in usable]) * 100
            pm = np.array([r['post'][p][0] for r in L]); lo = np.array([r['post'][p][1] for r in L]); hi = np.array([r['post'][p][2] for r in L])
            cov = np.mean((lo <= tv) & (tv <= hi)) * 100
            rows.append(dict(design=des, cens=int(c * 100), par=p, truth=tv, ml_bias=np.mean(mlv - tv), ml_rmse=np.sqrt(np.mean((mlv - tv) ** 2)),
                             ml_med=np.median(mlv - tv),
                             b_bias=np.mean(pm - tv), b_rmse=np.sqrt(np.mean((pm - tv) ** 2)), wald=wc, n_wald=len(usable),
                             cri=cov, width=np.mean(hi - lo), n=len(L), ess_min=min(r['ess'] for r in L),
                             ess_med=np.median([r['ess'] for r in L])))
    return rows

if __name__ == '__main__':
    which = sys.argv[1]
    rows = small() if which == 'small' else bayes()
    for r in rows: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
