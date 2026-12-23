import sys, os; sys.path.insert(0,'scripts'); import numpy as np, analyze as A
S=100; rng=np.random.default_rng(0); boots=[rng.integers(0,S,S) for _ in range(1000)]
R={}
for m in ('BeliefMem','BeliefMem-LX','BeliefMem-neg'): R.update(A.load(f'v009_dev/{m}',[m]))
R.update(A.load('v009_cand/GRU-beta',['GRU-beta']))
D=A.load('v009_dev/detrad',['BeliefMem','GRU-beta'])
for m in D: R[m+' detrad']=D[m]
M=[m for m in R]
for m in M: assert all((R[m][0][k]==R['BeliefMem'][0][k]).all() for k in ('log','track','frame','det'))
A.table_models(R,M,['ADE_long','hit2_long','NLL_long','cov90_long','AUROC_long','ADE_mveh_long','NLL_mveh_long'],'dev 600-699')
A.table_paired(R,M,'BeliefMem',[('long',A.long_mask),('mveh',lambda r:A.long_mask(r)&(r['cls']==0)&(r['speed']>1))],S,boots,'paired')
