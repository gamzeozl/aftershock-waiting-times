from core import *
rows=[]
for path in Path('legacy/output/jscs_simulation').glob('estimation_detail*.csv'):
 d=pd.read_csv(path);d=d[d.parameter=='alpha']
 if 'bound_distance' not in d: continue
 for keys,g in d.groupby(['generating_model','n','target_censoring','method']):
  failed=~g.converged;score=g.gradient_max>=.005;edge=g.bound_distance<=1e-5;other=~g.optimizer_success|~np.isfinite(g.logLik)
  rows.append([path.name,*keys,len(g),failed.sum(),(failed&score&~edge&~other).sum(),(failed&edge&~score&~other).sum(),(failed&edge&score&~other).sum(),(failed&other).sum(),((g.multistart_gain>.1)&failed).sum() if 'multistart_gain' in g else np.nan])
pd.DataFrame(rows,columns=['file','model','n','q','method','replications','failed','score_only','edge_only','both','optimizer_or_nonfinite','gain_over_0.1_failed']).to_csv(O/'original_failures.csv',index=False)
