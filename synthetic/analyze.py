import json, pandas as pd, numpy as np
from scipy.stats import wilcoxon
a=pd.DataFrame([json.loads(l) for l in open('master_schedule_results.jsonl')])
t=pd.DataFrame([json.loads(l) for l in open('truep_results.jsonl')])
c=pd.DataFrame([json.loads(l) for l in open('ccrh_results.jsonl')])
allp=pd.concat([a,t,c],ignore_index=True)
allp.to_csv('all_policies_fixed.csv',index=False)
# --- master-schedule table (72 jobs)
m=pd.concat([a,t]); per=m[m.policy=='periodic'].set_index('job_key').km; orc=m[m.policy=='oracle'].set_index('job_key').km
m['km_pct']=m.km/m.job_key.map(per)*100; m['cap']=(m.job_key.map(per)-m.km)/(m.job_key.map(per)-m.job_key.map(orc))*100
print("== MASTER SCHEDULE (72 jobs) ==")
print(m.groupby(['structure','policy']).agg(km=('km_pct','mean'),late=('late',lambda x:100*x.mean()),cap=('cap','mean')).round(1).unstack(0).to_string())
# --- best-in-class monotone (48 jobs, seeds 0-7)
d=allp[allp.seed<8]
km=d.pivot_table(index='job_key',columns='policy',values='km'); lt=d.pivot_table(index='job_key',columns='policy',values='late')
st=d.groupby('job_key').structure.first()
fam={'none':['periodic','ccrh_none'],'learned':['dfc','ccrh_learned'],'truep':['truep','ccrh_truep'],
     'report0.5':['report0.5','ccrh_report0.5'],'report0.8':['report0.8','ccrh_report0.8'],'perfect':['oracle','ccrh_oracle']}
dom={'none':['none'],'learned':['none','learned'],'truep':['none','learned','truep'],'report0.5':['none','learned','report0.5'],
     'report0.8':['none','learned','report0.8'],'perfect':list(fam)}
best={}; bestlate={}
for r,ds in dom.items():
    cols=[p for x in ds for p in fam[x]]
    # only policies meeting compliance (late<=1.5% realised) are admissible; periodic/oracle always 0
    sub=km[cols].where(lt[cols]<=0.015)
    best[r]=sub.min(axis=1); arg=sub.idxmin(axis=1)
    bestlate[r]=pd.Series([lt.loc[j,arg[j]] for j in km.index],index=km.index)
B=pd.DataFrame(best); BL=pd.DataFrame(bestlate)
gap=B['none']-B['perfect']; perk=km['periodic']
rows=[]
for r in dom:
    rows.append(pd.DataFrame(dict(structure=st,regime=r,km=B[r]/perk*100,late=BL[r]*100,cap=(B['none']-B[r])/gap*100)))
R=pd.concat(rows)
order=['none','learned','truep','report0.5','report0.8','perfect']
print("\n== BEST-IN-CLASS, information-monotone, compliance<=1.5% (48 jobs) ==")
T=R.groupby(['structure','regime']).agg(km=('km','mean'),late=('late','mean'),cap=('cap','mean'),cap_sd=('cap','std')).round(1)
print(T.reindex(pd.MultiIndex.from_product([['iid','sched','regime'],order])).to_string())
print('VOI none-perfect (% of periodic km):',(gap/perk*100).groupby(st).mean().round(1).to_dict())
for s in ['iid','sched','regime']:
    idx=st[st==s].index; x=B.loc[idx,'truep']; y=B.loc[idx,'report0.8']
    print(s,'report0.8 beats best forecaster:',int((y<x).sum()),'/',len(idx),'p=',round(wilcoxon(x,y).pvalue,4) if (x!=y).any() else 'na')
R.rename_axis('job_key').reset_index().to_csv('voi_best_in_class_fixed.csv',index=False); T.to_csv('voi_table_fixed.csv')
