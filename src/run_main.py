import json, time, numpy as np
from sim import *
t0=time.time()
allruns={r:[run(r,s) for s in SEEDS] for r in REGIMES}
print("time",time.time()-t0)
import pickle; pickle.dump(allruns,open("main_runs.pkl","wb"))
for r in REGIMES:
    a=summarise(allruns[r])
    print(r, {p:round(v["mean"],1) for p,v in a.items()})
