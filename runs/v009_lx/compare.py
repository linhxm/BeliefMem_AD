# v009 val comparisons (docs/v009.md V.2, V.3, V.4)
import sys, os; sys.path.insert(0,'scripts'); import numpy as np, analyze as A
S=150; rng=np.random.default_rng(0); boots=[rng.integers(0,S,S) for _ in range(1000)]
R=A.load('v009_beta',['BeliefMem'])
def parts(tag,ps,m):
    out={}
    for p in ps: out.update(A.load(f'{tag}/{p}',[m]).get(m,{}))
    return out
R['BeliefMem-LX']=parts('v009_lx',['s0','s1','s2'],'BeliefMem-LX')
for m in ('KF-Decay','BGM-robust-beta'):
    R[m]=parts('v009_rot','abc',m)      # records from before the fix are not on this machine; old numbers: runs/main logs
def check(ms):
    for m in ms:
        for s in R[m]: assert all((R[m][s][k]==R['BeliefMem'][s][k]).all() for k in ('log','track','frame','det')), (m,s)
strata=[('long',A.long_mask),('mveh',lambda r:A.long_mask(r)&(r['cls']==0)&(r['speed']>1))]
keys=['ADE_long','hit2_long','NLL_long','cov90_long','AUROC_long','ADE_mveh_long','NLL_mveh_long']
M=list(R); check(M)
A.table_models(R,M,keys,'val, 3 seeds'); A.table_paired(R,M,'BeliefMem',strata,S,boots,'paired')
neg=parts('v009_neg',['s0','s1','s2'],'BeliefMem-neg')
if neg:
    R={'BeliefMem':{s:R['BeliefMem'][s] for s in neg},'BeliefMem-neg':neg}; check(R)
    A.table_models(R,list(R),keys,'exploratory, negative information'); A.table_paired(R,list(R),'BeliefMem',strata,S,boots,'exploratory')
