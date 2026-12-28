
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fpm; from scipy.optimize import minimize; from multiprocessing import Pool
B0=np.array([[-4,5],[-9,9],[-4,3.5],[-6,3],[-7,3.5]],float)
B1=np.array([[-6,7],[-12,12],[-7,5],[-9,6],[-10,5]],float)   # widened
TH={'PGLB':(.06**(-1/2.4),.5,1.1,2.4,1.),'FPGLB':(.05**(-1/2.6),.55,.75,2.6,2.5)}
P=np.arange(1,100)/100
def fit(ly,yc,nC,p,B,rng,extra=()):
    n=len(ly); g=np.zeros(5)
    def f(v):
        e=np.zeros(5); e[:p]=v; val=fpm.L.nllg(e,ly,n,yc,nC,p,g); 
        if not np.isfinite(val): return 1e10,np.zeros(p)
        return val,g[:p].copy()
    y=np.exp(ly); base=np.array([np.log(np.quantile(np.r_[y,np.full(nC,np.exp(yc))],.6)),0.,0.,np.log(1.2),0.])
    S=[base]+[base+rng.normal(size=5)*np.array([.5,1.,.7,.7,1.]) for _ in range(7)]+list(extra)
    best=None
    for s in S:
        s=np.clip(s[:p],B[:p,0]+1e-3,B[:p,1]-1e-3)
        r=minimize(f,s,jac=True,method='L-BFGS-B',bounds=B[:p],options=dict(maxiter=1500,maxfun=3000,ftol=1e-13,gtol=1e-6))
        if best is None or r.fun<best.fun: best=r
    e=np.zeros(5); e[:p]=best.x; f(best.x); sc=np.abs(g[:p]).max(); db=np.minimum(best.x-B[:p,0],B[:p,1]-best.x)
    strict=bool(best.success and sc<.005 and db.min()>1e-5)
    return e,-best.fun,strict,db,sc
def one(a):
    mi,model,n,cens,r=a; th=TH[model]; p=4 if model=='PGLB' else 5
    rng=np.random.default_rng([20261228,mi,n,cens,r]); yc=fpm.qY(.6,th) if cens else None
    ly,lc,nC=fpm.sim(rng,n,th,yc); q=np.array(QG[model]); o=[mi,n,cens,r,len(ly)]
    prevE=None; m=ly.max()
    for B in (B0,B1):
        nu=1+np.exp(B[3,1])*.99; X=[np.array([m,np.log(d/(1-d)),-np.log(nu),B[3,1]-.01,0.]) for d in (.02,.1)]
        if prevE is not None: X.append(prevE)
        e,l,st,db,sc=fit(ly,lc,nC,p,B,np.random.default_rng([7,mi,n,cens,r]),X); t=fpm.nat(e); prevE=e.copy()
        o+=[l,st,db[3]<=1e-5 and e[3]<0,db[3]<=1e-5 and e[3]>0,db.min()<=1e-5,sc,*t,np.abs(fpm.cdfY(q,*t)-P).max()]
    return o
QG={m:[fpm.qY(x,TH[m]) for x in P] for m in TH}
if __name__=='__main__':
    R=int(sys.argv[1]); T=[(mi,m,n,c,r) for mi,m in enumerate(TH) for n in(30,50,100) for c in(0,40) for r in range(R)]
    with Pool(2) as pool: X=np.array(pool.map(one,T,chunksize=20),float)
    np.save(sys.argv[2],X)
