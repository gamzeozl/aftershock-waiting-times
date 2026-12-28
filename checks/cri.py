
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fpm, mlsim; from scipy.stats import qmc,norm; from scipy.special import gammaln; from multiprocessing import Pool
SD=np.array([1,1.5,1,1,1.]); M0=np.array([1.2,0,0,0,0.])
A=(.05**(-1/2.6),.55,.75,2.6,2.5); Bt=(1.22,.20,1.5,1.8,5.)
def shifted():
    w=fpm.work(*A); return M0+np.sign(M0-w)*SD
DS={'A':(A,M0,0),'B':(Bt,M0,1),'C':(A,shifted(),0)}
LV=[15,17,19,21]
Zs=None
def init():
    global Zs; Zs=[np.load(f'{os.path.dirname(os.path.abspath(__file__))}/sob{j}.npy',mmap_mode='r') for j in range(4)]
def LLm(E,ly,yc,nC):
    o=np.empty(len(E)); fpm.L.llmany(np.ascontiguousarray(E),len(E),ly,len(ly),yc,nC,o); return o
def summ(E,lw):
    w=np.exp(lw-lw.max()); w/=w.sum(); ess=1/(w**2).sum(); res=[]
    for j,tr in ((4,np.exp),(1,lambda x:1/(1+np.exp(-x))),(0,np.exp)):
        v=E[:,j]; o=np.argsort(v); c=np.cumsum(w[o]); lo,hi=v[o][np.searchsorted(c,.025)],v[o][min(np.searchsorted(c,.975),len(v)-1)]
        res+=[tr(lo),tr(hi),(w*tr(v)).sum()]
    return ess,res,w
def one(a):
    d,c,r=a; th,m,ds=DS[d]; yc=fpm.qY(.6,th) if c else None
    ly,lc,nC=fpm.sim(np.random.default_rng([99,ds,c,r]),50,th,yc)
    per={}; used=None; stop=None
    for lv in LV:
        N=2**lv; prev=0 if not per else per['N']
        L=[]
        for j in range(4):
            E=m+SD*Zs[j][:N]; L.append(summ(E,LLm(E,ly,lc,nC)))
        cur=dict(N=N,ess=min(x[0] for x in L),R=np.array([x[1] for x in L])); per[lv]=cur; per['N']=N; last=(j,E,L[3][2])
        if stop is None and (cur['ess']>=120 or lv==19): stop=lv
        if stop is not None and (cur['ess']>=120 or lv==21): break
    # second method: multivariate t (5 df) proposal, moments refined over two pilot rounds
    E,w=last[1],last[2]; mu=w@E; S=np.cov(E.T,aweights=w)+1e-6*np.eye(5); df=5
    def tprop(j,N,mu,S):
        u=qmc.Sobol(6,seed=[4242,j,ds,c,r][1]*7919+r*31+c+1000*ds+ord(d)).random(N); u=np.clip(u,1e-12,1-1e-12)
        from scipy.stats import chi2
        g=chi2.ppf(u[:,5],df)/df; Lc=np.linalg.cholesky(S); X=norm.ppf(u[:,:5])/np.sqrt(g)[:,None]; E=mu+X@Lc.T
        lq=-(df+5)/2*np.log1p((X**2).sum(1)/df)
        lp=-.5*(((E-m)/SD)**2).sum(1)
        E=np.clip(E,-50,50); l=LLm(E,ly,lc,nC)+lp-lq; l[~np.isfinite(l)]=-1e300; return E,l
    for k in range(3):
        E,l=tprop(10+k,2**14,mu,1.5*S); e,_,w=summ(E,l); mu=w@E; S=np.cov(E.T,aweights=w)+1e-6*np.eye(5)
    T=[]
    for j in range(4):
        E,l=tprop(j,2**16,mu,1.5*S); T.append(summ(E,l))
    t2=np.array([x[1] for x in T]); et=min(x[0] for x in T)
    a0=per[stop]; hi=per[max(k for k in per if k!='N')]
    return dict(d=d,c=c,r=r,stop=stop,ess=a0['ess'],R=a0['R'],maxlv=max(k for k in per if k!='N'),essH=hi['ess'],RH=hi['R'],essT=et,RT=t2)
def ml(a):
    d,c,r=a; th,m,ds=DS[d]; yc=fpm.qY(.6,th) if c else None
    ly,lc,nC=fpm.sim(np.random.default_rng([99,ds,c,r]),50,th,yc)
    e,l,st,db,sc=mlsim.fit(ly,lc,nC,5,mlsim.B0,np.random.default_rng([8,ds,c,r]))
    H=np.zeros((5,5)); g1=np.zeros(5);g2=np.zeros(5);h=1e-4
    for j in range(5):
        x=e.copy();x[j]+=h;fpm.L.nllg(x,ly,len(ly),lc,nC,5,g1);x[j]-=2*h;fpm.L.nllg(x,ly,len(ly),lc,nC,5,g2);H[j]=(g1-g2)/(2*h)
    H=(H+H.T)/2; ev=np.linalg.eigvalsh(H); ok=bool(np.all(np.isfinite(H)) and ev.min()>0 and ev.max()/ev.min()<1e9); w=fpm.work(*th); cov=[np.nan]*3
    if ok:
        se=np.sqrt(np.diag(np.linalg.inv(H))); cov=[float(abs(e[j]-w[j])<=1.959964*se[j]) for j in (1,0,4)]
    return [ord(d),c,r,ok,st,*cov]
if __name__=='__main__':
    import pickle
    h=os.path.dirname(os.path.abspath(__file__))
    for j in range(4):
        u=qmc.Sobol(5,seed=2026+j).random_base2(21); np.save(f'{h}/sob{j}.npy',norm.ppf(np.clip(u,1e-15,1-1e-16)))
    n=int(sys.argv[1]); T=[(d,c,r) for d in DS for c in (0,40) for r in range(n)]
    with Pool(2,initializer=init) as p: X=p.map(one,T,chunksize=2)
    with Pool(2) as p: Q=p.map(ml,[t for t in T if t[0]!='C'],chunksize=5)
    pickle.dump((X,Q),open(sys.argv[2],'wb'))
