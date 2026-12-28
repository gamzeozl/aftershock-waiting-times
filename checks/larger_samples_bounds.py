
import sys,os,numpy as np,pandas as pd; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); L_=H+'/../legacy/'; sys.path.insert(1,L_+'analysis')
import fpm,mlsim,importlib.util; from multiprocessing import Pool
src=open(L_+'analysis/simulate_fpglb_jscs.py').read()
sp=importlib.util.spec_from_file_location('simleg',L_+'analysis/simulate_fpglb_jscs.py'); S=importlib.util.module_from_spec(sp); sys.modules['simleg']=S; sp.loader.exec_module(S)
A={}
def ini():
    for f in('fpglb_R300','pglb_R500'):
        d=pd.read_csv(L_+f'output/jscs_simulation/estimation_detail_{f}_multistart.csv'); d=d[d.method=='CML']
        for k,g in d.groupby(['scenario','n','target_censoring','replication']): A[(k[0],k[1],round(100*k[2]),k[3])]=(g.logLik.iloc[0],bool(g.converged.iloc[0]),float(g.bound_distance.iloc[0]),dict(zip(g.parameter,g.estimate)))
P=np.arange(1,100)/100; Q={}
for s in('S5','S7'):
    c=S.SCENARIO_MAP[s]; Q[s]=np.array([(S.mixture_quantile_z(p,c)/c.alpha)**(1/c.nu) for p in P])
def one(k):
    s,n,c,r=k; sc=S.SCENARIO_MAP[s]; rng=np.random.default_rng(np.random.SeedSequence([S.BASE_SEED,int(s[1:]),n,c,r,1])); y,cy,_=S.generate_sample(sc,n,c/100,rng)
    ly=np.log(y); nC=len(cy); lc=float(np.log(cy[0])) if nC else 0.; p=4 if s=='S7' else 5; l0,cv,bd,e=A[k]; e={**dict(tau=1.),**e}
    w=fpm.work(e['alpha']**(-1/e['nu']),min(max(e['delta'],1e-6),1-1e-6),e['kappa'],e['nu'],e['tau']); chk=S.log_likelihood_y(y,cy,e)-l0; my=fpm.L.ll(w,ly,n-nC,lc,nC)-(l0+y.sum())
    q=Q[s]; f=lambda t:np.abs(fpm.cdfY(q,*t)-P).max(); t=fpm.nat(w); o=[p,n,c,r,chk,my,cv,bd<=1e-5,t[0],t[1],t[3],f(t)]; prev=[w]; M=y.max(); base=l0+y.sum()
    for B in(mlsim.B0,mlsim.B1):
        nu=1+np.exp(B[3,1])*.99; X=[np.array([M,np.log(d/(1-d)),-np.log(nu),B[3,1]-.01,0.]) for d in(.02,.1)]
        e_,l,st,db,sc_=mlsim.fit(ly,lc,nC,p,B,np.random.default_rng([7,p,n,c,r]),X+prev); prev.append(e_.copy()); t=fpm.nat(e_)
        o+=[l-base,st,db[3]<=1e-5 and e_[3]<0,db[3]<=1e-5 and e_[3]>0,t[0],t[1],t[3],f(t)]
    return o
if __name__=='__main__':
    ini(); K=sorted(A); m=int(sys.argv[1]); K=K[::m]
    with Pool(2) as p: np.save(H+'/large.npy',np.array(p.map(one,K,chunksize=10),float))
