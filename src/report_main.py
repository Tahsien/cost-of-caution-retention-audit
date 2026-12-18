import pickle, json, numpy as np
from sim import *
R=pickle.load(open("main_runs.pkl","rb"))
out={}
for ch in [False,True]:
    for r in REGIMES:
        a=summarise(R[r],charge_train=ch)
        out[f"{r}|{ch}"]=a
        print(r,"charged" if ch else "base", " ".join(f"{p}:{v['mean']:.1f}±{v['sd']:.1f}" for p,v in a.items()))
for r in REGIMES:
    a=out[f"{r}|False"]
    print(r,"harm|contact", {p:round(v['harm_given_contact']*100,1) for p,v in a.items() if p!='none'}, "contacts", {p:round(v['contacts_per_month']) for p,v in a.items()})
# approval rates and cap binding
for r in REGIMES:
    ap={g:np.mean([m['res'][g]['approve'] for run_ in R[r] for m in run_ if m['t']>12]) for g in ['normal','bernstein']}
    tc=np.mean([m['train'] for run_ in R[r] for m in run_ if m['t']>12])*1000
    print(r,"approval post",{k:round(v,2) for k,v in ap.items()},"train charge x1000",round(tc,1))
json.dump(out,open("../results/main_summary.json","w"),indent=1)
