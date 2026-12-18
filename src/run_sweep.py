import json, numpy as np
from sim import *
res={}
for n in [250,500,1000,2000]:
    for e in [0.05,0.10,0.15,0.30]:
        feas = e*n <= CAP*(N_ORD+n)
        for r in REGIMES:
            runs=[run(r,s,n_aud=n,e=e) for s in SEEDS]
            a=summarise(runs)
            res[f"{n}|{e}|{r}"]=dict(feasible=bool(feas),**{p:a[p]["mean"] for p in ["rolling","normal","bernstein","explore"]},
               sd_normal=a["normal"]["sd"], sd_bern=a["bernstein"]["sd"])
        print(n,e,feas,{r:(round(res[f'{n}|{e}|{r}']['rolling'],1),round(res[f'{n}|{e}|{r}']['normal'],1),round(res[f'{n}|{e}|{r}']['bernstein'],1)) for r in ["stationary","abrupt","gradual"]},flush=True)
json.dump(res,open("../results/sweep.json","w"),indent=1)
