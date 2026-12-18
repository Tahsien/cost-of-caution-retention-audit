"""Bound calibration (R1.5): frozen policy, fresh independent audits, 2,000 replicates, Wilson 95% CIs."""
import json, numpy as np
from sim import *
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(100*p,1),round(100*(c-h),1),round(100*(c+h),1)]
rng=np.random.default_rng(20261218)
hist=[batch(rng,N_HIST,"stationary",t,E_TRAIN) for t in range(-3,1)]
tau,cut=fit_tlearner(hist)
c=C0
pos=lambda x:(tau(x)>=cut).astype(float)                 # profitable top-20% policy
lo=np.quantile(tau(np.vstack([h["x"] for h in hist])),0.20)
neg=lambda x:(tau(x)<=lo).astype(float)                  # deliberately negative: bottom-20% policy
def truev(pol,u):
    x=rng.normal(size=(2_000_000,2)); p0,p1=probs(x,u,0); return float(np.mean(pol(x)*(p1-p0-c)))
V={"pos_u0":truev(pos,0),"neg_u0":truev(neg,0),"pos_u1":truev(pos,1)}
print({k:round(v*1000,2) for k,v in V.items()})
REPS=2000; out={"true_values_x1000":{k:v*1000 for k,v in V.items()},"reps":REPS,"cells":{}}
for n in [500,1000,2500]:
    for e in [0.15,0.50]:
        cnt={k:0 for k in ["covN","covB","frN","frB","faN","faB","lagN","lagB"]}
        for _ in range(REPS):
            # audits drawn from the stationary (pre-change) distribution
            b=batch(rng,n,"stationary",1,e)
            zp=audit_z(pos(b["x"]),b,e,c); zn=audit_z(neg(b["x"]),b,e,c)
            LNp,LBp=lb_normal(zp),lb_bernstein(zp,e,c); LNn,LBn=lb_normal(zn),lb_bernstein(zn,e,c)
            cnt["covN"]+=LNp<=V["pos_u0"]; cnt["covB"]+=LBp<=V["pos_u0"]
            cnt["frN"]+=LNp<=0; cnt["frB"]+=LBp<=0
            cnt["faN"]+=LNn>0; cnt["faB"]+=LBn>0
            # lag: same pre-change audit used to approve the policy for a post-abrupt month (true value pos_u1)
            if V["pos_u1"]<0: cnt["lagN"]+=LNp>0; cnt["lagB"]+=LBp>0
        out["cells"][f"{n}|{e}"]={k:wilson(v,REPS) for k,v in cnt.items()}
        print(n,e,{k:out['cells'][f'{n}|{e}'][k][0] for k in cnt})
json.dump(out,open("../results/calib.json","w"),indent=1)
