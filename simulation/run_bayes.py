"""Matched ML / Bayesian experiment at n = 50 under three prior-truth configurations.

A: original design (truth of the submitted study, primary prior).
B: truth placed 0.4-1.6 prior SDs from the prior centre in every working coordinate.
C: truth of A, prior means moved one prior SD further from the truth in every coordinate.
A and C use identical data sets, so their ML results coincide.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, HERE)
import fpglb as F

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
N = 50
SD = np.array([1.0, 1.5, 1.0, 1.0, 1.0])
M0 = np.array([1.2, 0.0, 0.0, 0.0, 0.0])
TA = dict(sigma=F.alpha_to_sigma(0.05, 2.6), delta=0.55, kappa=0.75, nu=2.6, tau=2.5)
TB = dict(sigma=float(np.exp(0.2)), delta=0.20, kappa=1.5, nu=1.8, tau=5.0)
wA = F.working(**TA)
MC = M0 + np.sign(M0 - wA) * SD
DESIGNS = {'A': (TA, M0, 'A'), 'B': (TB, M0, 'B'), 'C': (TA, MC, 'A')}


def one(args):
    des, cens, rep = args
    th, pm, dataset = DESIGNS[des]
    rng = np.random.default_rng([ord(dataset), int(cens * 100), rep])
    c = F.quantile(0.6, **th)[0] if cens else None
    x, cs = F.simulate(rng, N, **th, cens_point=c)
    out = dict(design=des, cens=cens, rep=rep)
    if des != 'C':
        r = F.fit(x, cs, 'FPGLB', rng)
        est = F.natural(r['w'])
        wd = F.wald(x, cs, r)
        out.update(strict=r['strict'], ml={k: float(v) for k, v in est.items()},
                   wald=None if wd is None else {k: [float(a), float(b)] for k, (a, b) in wd.items()})
    rng2 = np.random.default_rng([ord(des), 7, int(cens * 100), rep])
    post, ess = F.sobol_posterior(x, cs, pm, SD, rng2)
    out.update(post={k: [float(v) for v in t] for k, t in post.items()}, ess=ess)
    return out


if __name__ == '__main__':
    jobs = [(d, c, r) for d in ('A', 'B', 'C') for c in (0.0, 0.4) for r in range(NS)]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=4)
    json.dump(dict(truth={'A': TA, 'B': TB}, priors={'A': M0.tolist(), 'B': M0.tolist(), 'C': MC.tolist()},
                   results=res), open(os.path.join(HERE,'bayes_results.json'), 'w'))
    print('done', len(res))
