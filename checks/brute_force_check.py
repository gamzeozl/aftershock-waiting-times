"""Prior integration with 2^20 Sobol points for the samples whose coverage status differs between the two methods.

Reads archived_credible_interval_check.csv and writes brute.npy.
"""

import sys,os,numpy as np,pandas as pd; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import archived_replicates as A, cri
from multiprocessing import Pool
from scipy.stats import qmc,norm
Z=None
def ini():
    global Z; Z=[np.load(f"{H}/sob{j}.npy",mmap_mode="r") for j in range(4)]
def one(a):
    d,c,r=a; th,m,ds=A.DS[d]; c=c/100; rng=np.random.default_rng([ord(ds),int(c*100),r]); cp=A.QC[ds,.4] if c else None
    x,cs=A.F.simulate(rng,50,**th,cens_point=cp); ly=np.log(np.log(x[~cs])); nC=int(cs.sum()); lc=float(np.log(np.log(cp))) if c else 0.
    S=[];e=[]
    for j in range(4):
        E=np.asarray(m+A.SD*Z[j][:2**20]); q,res,w=cri.summ(E,A.LL(E,ly,lc,nC)); S.append(res); e.append(q)
    S=np.array(S); return [ord(d),int(c*100),r,min(e),S[:,0].mean(),S[:,1].mean()]
if __name__=="__main__":
    for j in range(4):   # same Sobol points as cri.py
        if not os.path.exists(f"{H}/sob{j}.npy"): np.save(f"{H}/sob{j}.npy",norm.ppf(np.clip(qmc.Sobol(5,seed=2026+j).random_base2(21),1e-15,1-1e-16)))
    q=pd.read_csv(H+"/archived_credible_interval_check.csv"); q=q[q.chg]; J=list(zip(q.d,q.c.astype(int),q.rep.astype(int)))
    if len(sys.argv)>1: J=J[:int(sys.argv[1])]
    with Pool(2,initializer=ini) as p: np.save(H+"/brute.npy",np.array(p.map(one,J,chunksize=1)))
