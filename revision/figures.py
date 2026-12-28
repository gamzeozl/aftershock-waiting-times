"""Figures 1-3 and 5-11 of the paper. Run from the repository root; needs the AFAD files in data/ (see data/README.md)."""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import gammaincc, gammaln
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.titlelocation': 'left', 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
OUT = 'revision/out/'; os.makedirs('publication', exist_ok=True)
BLACK, RUST, BLUE, NAVY, MID, LIGHT, GREY = '#222222', '#B5452C', '#2F6C8F', '#0B2545', '#2D6A9F', '#5C9BC4', '#8A8A8A'
REF = dict(color='#444444', ls=(0, (4, 3)), lw=1)
MOD = {'LB': (BLUE, '-.'), 'PGLB': (RUST, '--'), 'FPGLB': (BLACK, '-')}


def grid(r, c, size, **k): return plt.subplots(r, c, figsize=size, layout='constrained', **k)
def done(fig, name): fig.savefig(f'publication/{name}.pdf'); plt.close(fig)


def comps(y, s, d, k, nu, t):
    """Density and survival of Y = log X."""
    z = (y / s) ** nu; lz = np.log(z)
    f = ((1 - d) * np.exp(k * lz - z - gammaln(k)) + d * np.exp((k + t) * lz - z - gammaln(k + t))) * nu / y
    return f, (1 - d) * gammaincc(k, z) + d * gammaincc(k + t, z)


fits = pd.read_csv(OUT + 'catalogue_bounds_check.csv'); fits = fits[(fits.bounds == 'code') & (fits.design == 'reference')]
def par(p, m): r = fits[(fits.series == p) & (fits.model == m)].iloc[0]; return r.sigma, r.delta, r.kappa, r.nu, r.tau
ints = pd.read_csv('data/afad_interevent_times_m25.csv'); cat = pd.read_csv('data/afad_2023_11il_m25.csv', parse_dates=['eventDate'])

# Figure 1
fig, ax = grid(1, 2, (6.9, 2.7)); x = np.geomspace(1.00001, 2e4, 3000)
for lab, a, d, k, nu, t, c, ls in (('LB', .05, .4, 1, 2, 1, BLUE, '-.'), (r'PGLB: $\kappa=0.55,\ \nu=3$', .015, .25, .55, 3, 1, RUST, '--'),
                                   (r'FPGLB: $\tau=0.35$', .015, .25, .55, 3, .35, BLACK, '-'), (r'FPGLB: $\tau=3$', .015, .25, .55, 3, 3, GREY, '-')):
    f, s = comps(np.log(x), a ** (-1 / nu), d, k, nu, t)
    ax[0].plot(x, f / x, color=c, ls=ls, lw=1.5, label=lab); ax[1].plot(x, f / x / s, color=c, ls=ls, lw=1.5)
for q, t, l in zip(ax, ('Density', 'Hazard'), ('$f(x)$', '$h(x)$')): q.set(xscale='log', xlabel='$x$ (log scale)', ylabel=l, title=t); q.set_ylim(-.001, None)
ax[0].legend(loc='upper right'); done(fig, 'fig1')

# Figure 2
g = pd.read_csv(OUT + 'paired_coordinates.csv'); fig, ax = grid(1, 2, (6.9, 3.0))
for q, m in zip(ax, ('PGLB', 'FPGLB')):
    for i, (_, a) in enumerate(g[g.model == m].groupby(['n', 'censor'])):
        for sh, fd, tr, c, lab, mk in ((-.15, 'sigma_est', 'true_sigma', BLUE, r'$\sigma$', 'o'), (.15, 'alpha_fit', 'true_alpha', RUST, r'$\alpha$', 's')):
            p = np.percentile(np.log10(a[fd] / a[tr]), [10, 25, 50, 75, 90])
            q.vlines(i + sh, p[0], p[4], color=c, lw=1.3); q.vlines(i + sh, p[1], p[3], color=c, lw=6)
            q.scatter(i + sh, p[2], s=18, marker=mk, color='white', edgecolor=c, zorder=5, label=lab if i == 0 else None)
    q.axhline(0, zorder=0, **REF); q.set(title=m, xlabel='Sample size / censoring', ylabel=r'$\log_{10}$(estimate / truth)', xlim=(-.5, 2.5))
    q.set_xticks([0, 1, 2], ['50 / 40%', '250 / 40%', '1,000 / 0%'])
ax[0].legend(loc='lower right'); done(fig, 'fig2')

# Figure 3
J = json.load(open('simulation/bayes_results.json')); fig, ax = grid(2, 3, (7.2, 4.4), sharey='col')
lab = dict(A='A: original design', B='B: truth away from prior', C='C: shifted prior')
for i, c in enumerate((0., .4)):
    for j, d in enumerate('ABC'):
        A = np.array(sorted(r['post']['tau'] for r in J['results'] if r['design'] == d and r['cens'] == c))
        tv = J['truth']['B' if d == 'B' else 'A']['tau']; k = np.arange(len(A)); ok = (A[:, 1] <= tv) & (tv <= A[:, 2]); q = ax[i, j]
        q.vlines(k[ok], A[ok, 1], A[ok, 2], color='#A9C7DB', lw=.7); q.vlines(k[~ok], A[~ok, 1], A[~ok, 2], color='#C8452F', lw=.8)
        q.plot(k, A[:, 0], color=NAVY, lw=1.2); q.axhline(tv, color='black', ls=(0, (4, 3)), lw=1); q.set_title(f'{lab[d]}, {int(100 * c)}% censored', fontsize=8)
        if i: q.set_xlabel('Samples ordered by posterior mean', fontsize=8)
        if j == 0: q.set_ylabel('Component separation')
done(fig, 'fig3')

# Figure 5
co = pd.read_csv(OUT + 'completeness.csv'); days = (cat.eventDate - pd.Timestamp('2023-02-06 01:17:32')).dt.total_seconds() / 86400
fig, ax = grid(1, 2, (6.9, 3.0))
for p, c, ls in (('All', BLACK, '-'), ('Kahramanmaraş', RUST, '--'), ('Malatya', BLUE, '-.')):
    x = np.sort(days if p == 'All' else days[cat.analysisProvince == p]); ax[0].step(x, np.arange(1, len(x) + 1), where='post', color=c, ls=ls, lw=1.5, label='Pooled' if p == 'All' else p)
ax[0].set(xlabel='Days since catalogue start', ylabel='Cumulative recorded events', xlim=(-8, 375), ylim=(-200, 10000))
for (a, b), (c, m) in {(0, 1): (NAVY, 'o'), (1, 7): (MID, 's'), (7, 30): (LIGHT, '^'), (30, 365): (GREY, 'D')}.items():
    g = co[(co.day0 == a) & (co.day1 == b)]; ax[1].plot(g.threshold, g.GOF, color=c, marker=m, ms=3.6, lw=1.3, label=f'Days {a}–{b}')
ax[1].axhline(90, zorder=0, **REF); ax[1].set(xlabel='Candidate magnitude threshold', ylabel='Goodness of fit (%)', xlim=(2.4, 5.1), ylim=(60, 100.5))
ax[0].legend(loc='lower right', bbox_to_anchor=(1, .42)); ax[1].legend(loc='lower right'); done(fig, 'fig5')

# Figure 6
fig, ax = grid(2, 2, (6.6, 4.7))
for q, p in zip(ax.flat, ('All', 'Kahramanmaraş', 'Malatya', 'Osmaniye')):
    v = np.sort((ints if p == 'All' else ints[ints.analysisProvince == p]).interval_seconds / 60)
    q.step(v, np.arange(len(v), 0, -1) / len(v), where='pre', color='#B5B5B5', lw=2.6, label='Observed exact gaps'); t = np.geomspace(v.min(), v.max(), 320)
    for m, (c, ls) in MOD.items(): q.plot(t, comps(np.log1p(t), *par(p, m))[1], color=c, ls=ls, lw=1.3, label=m)
    q.set(xscale='log', yscale='log', ylim=(max(1e-4, .5 / len(v)), 1.5), title='Pooled' if p == 'All' else p, xlabel='Minutes', ylabel='Survival')
ax[0, 0].legend(loc='lower left'); done(fig, 'fig6')

# Figure 7
pr = pd.read_csv(OUT + 'profile_detail.csv'); fig, ax = grid(1, 2, (5.0, 2.1), sharey=True)
for q, p in zip(ax, ('Malatya', 'Osmaniye')):
    a = pr[pr.province == p].sort_values('delta'); q.plot(a.delta, a.LR, color=BLUE, lw=1.5); q.axhline(3.84, color=RUST, ls=(0, (4, 3)), lw=1); q.set(title=p, xlabel='Mixture weight', ylim=(-.3, 12.3))
ax[0].set_ylabel('Profile LR statistic'); done(fig, 'fig7')

# Figure 8
fig, ax = grid(1, 2, (6.9, 2.9))
for sf, l, c, ls in (('', 'Primary', BLACK, '-'), ('_tight', 'Narrow', RUST, '--'), ('_wide', 'Wide', BLUE, '-.'), ('_original', 'Transported', GREY, '-')):
    a = np.load(OUT + f'tempered_HMC_draws{sf}.npz')['draws']
    for q, j in zip(ax, (1, 4)): s = np.sort(a[:, :, j].ravel()); q.plot(s, np.arange(1, len(s) + 1) / len(s), color=c, ls=ls, lw=1.4, label=l)
ax[0].set(xlabel='Mixing weight', ylabel='Posterior cumulative probability', xlim=(-.01, 1.01)); ax[1].set(xlabel='Component separation', xlim=(0, 3.5))
ax[1].axvline(1, zorder=0, **REF); ax[0].legend(loc='lower right'); done(fig, 'fig8')

# Figure 9
o = ['Adana', 'Adıyaman', 'Diyarbakır', 'Elazığ', 'Gaziantep', 'Hatay', 'Kahramanmaraş', 'Kilis', 'Malatya', 'Osmaniye', 'Şanlıurfa']
fig, ax = grid(1, 1, (5.0, 2.8)); b = ax.bar(range(11), cat.analysisProvince.value_counts()[o], color=BLUE, width=.75); ax.bar_label(b, fontsize=7.5, padding=2)
ax.set_xticks(range(11), o, rotation=40, ha='right', rotation_mode='anchor'); ax.set(ylabel=r'Recorded events ($M\geq2.5$)', ylim=(0, 4400)); done(fig, 'fig9')

# Figure 10
o.remove('Kilis'); MN = fits.groupby('series').MN.first(); fig, ax = grid(5, 2, (6.6, 9.0))
for q, p in zip(ax.flat, o):
    y = np.log1p(ints[ints.analysisProvince == p].interval_seconds / 60); gy = np.linspace(1e-3, max(np.quantile(y, .995) * 1.12, 1), 500)
    q.hist(y, bins='fd', density=True, color='#C3D8E6', edgecolor='white', lw=.6); q.plot(gy, comps(gy, *par(p, MN[p]))[0], color=RUST, lw=1.5)
    q.set(title=f'{p}: {MN[p]}', xlabel=r'$\log X$', ylabel='Density')
done(fig, 'fig10')

# Figure 11
B = fits.pivot_table(index='series', columns='model', values='BIC'); gn = pd.Series({p: B.loc[p, 'LB'] - B.loc[p, MN[p]] for p in o}).sort_values(kind='stable')
fig, ax = grid(1, 1, (4.7, 2.8)); ax.barh(range(10), gn, color=BLUE, height=.72); ax.axvline(2, zorder=0, **REF)
for i, v in enumerate(gn): ax.text(max(v, 2) + 1, i, f'{v:.2f}', va='center', fontsize=7.5)
ax.set_yticks(range(10), gn.index); ax.set(xlabel='BIC gain relative to LB', xlim=(0, 86)); done(fig, 'fig11')
