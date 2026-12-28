"""Small-sample likelihood experiment (Table 2 of the revision), R replications per cell."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, HERE)
import fpglb as F

R = int(sys.argv[1]) if len(sys.argv) > 1 else 500
TRUTH = {'PGLB': (0.06, 0.50, 1.10, 2.40, 1.0), 'FPGLB': (0.05, 0.55, 0.75, 2.60, 2.50)}


def one(args):
    model, n, cens, rep = args
    a, d, k, nu, t = TRUTH[model]
    th = dict(sigma=F.alpha_to_sigma(a, nu), delta=d, kappa=k, nu=nu, tau=t)
    seed = [1 if model == 'FPGLB' else 2, n, int(cens * 100), rep]
    rng = np.random.default_rng(seed)
    c = F.quantile(0.6, **th)[0] if cens else None
    x, cs = F.simulate(rng, n, **th, cens_point=c)
    r = F.fit(x, cs, model, rng)
    est = F.natural(r['w'])
    # distributional error on interior grid
    p = np.arange(1, 100) / 100
    q0 = F.quantile(p, **th)
    D = float(np.max(np.abs(F.cdf(q0, **{k_: float(v) for k_, v in est.items()}) - p)))
    return dict(model=model, n=n, cens=cens, rep=rep, strict=r['strict'], success=r['success'],
                maxscore=r['maxscore'], bounddist=r['bounddist'], D=D,
                **{k_: float(v) for k_, v in est.items()})


if __name__ == '__main__':
    jobs = [(m, n, c, r) for m in ('FPGLB', 'PGLB') for n in (30, 50, 100) for c in (0.0, 0.4) for r in range(R)]
    with Pool(2) as pool:
        out = pool.map(one, jobs, chunksize=10)
    json.dump(out, open(os.path.join(HERE,'small_results.json'), 'w'))
    print('done', len(out))
