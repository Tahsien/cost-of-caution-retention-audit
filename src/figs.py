import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sim import REGIMES
plt.rcParams.update({"font.size":7,"font.family":"serif","axes.spines.top":False,"axes.spines.right":False})
S=json.load(open("../results/main_summary.json")); SW=json.load(open("../results/sweep.json"))
lab={"stationary":"Stationary","covariate":"Covariate","gradual":"Gradual","recurring":"Recurring","abrupt":"Abrupt","cost":"Cost rise"}
pols=["static","rolling","margin","normal","bernstein","explore","oracle"]
pl={"static":"Static","rolling":"Rolling","margin":"Margin","normal":"Normal gate","bernstein":"EB gate","explore":"Rolling+audit (no gate)","oracle":"Oracle"}
col={"static":"#8c8c8c","rolling":"#1f5fa8","margin":"#6fa8dc","normal":"#e08214","bernstein":"#2d8a4e","explore":"#9e4fa5","oracle":"#222222"}
# Fig 2
fig,ax=plt.subplots(figsize=(7.1,2.2)); w=0.115; x=np.arange(6)
for i,p in enumerate(pols):
    m=[S[f"{r}|False"][p]["mean"] for r in REGIMES]; s=[S[f"{r}|False"][p]["sd"] for r in REGIMES]
    ax.bar(x+(i-3)*w,m,w,yerr=s,capsize=1,error_kw={"lw":0.6},color=col[p],label=pl[p])
ax.axhline(0,color="k",lw=0.6); ax.set_xticks(x); ax.set_xticklabels([lab[r] for r in REGIMES])
ax.set_ylabel("Net value per eligible\ncustomer ×1,000"); ax.legend(ncol=7,frameon=False,fontsize=6,loc="upper center",bbox_to_anchor=(0.5,1.15))
fig.tight_layout(); fig.savefig("../figures/fig2_policies.pdf"); plt.close()
# Fig 3 kappa
N=1650; na=1000; k0=0.004; ks=np.linspace(0,0.02,41)
fig,axs=plt.subplots(1,6,figsize=(7.1,1.75),sharey=False)
kstar={}
for ax,r in zip(axs,REGIMES):
    for p in ["normal","bernstein"]:
        v0=S[f"{r}|False"][p]["mean"]; ax.plot(ks*1000,v0-(ks-k0)*na/N*1000,color=col[p],lw=1,label=pl[p])
        for b in ["rolling","none"]:
            vb=S[f"{r}|False"][b]["mean"]; kstar[f"{r}|{p}|{b}"]=k0+(v0-vb)/1000*N/na
    ax.axhline(S[f"{r}|False"]["rolling"]["mean"],color=col["rolling"],ls="--",lw=0.8,label="Rolling")
    ax.axhline(0,color="k",lw=0.6,ls=":",label="No action")
    ax.axvline(4,color="grey",lw=0.4); ax.set_title(lab[r],fontsize=7); ax.set_xlabel("κ ×1,000")
axs[0].set_ylabel("Net value ×1,000"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,frameon=False,fontsize=6,loc="upper center")
fig.tight_layout(rect=(0,0,1,0.88)); fig.savefig("../figures/fig3_kappa.pdf"); plt.close()
json.dump(kstar,open("../results/kstar.json","w"),indent=1)
for k,v in kstar.items(): print(k,round(v*1000,2))
# Fig 4 sweep
fig,axs=plt.subplots(1,3,figsize=(7.1,1.9))
for ax,r in zip(axs,["stationary","gradual","abrupt"]):
    for e,ls in zip([0.05,0.10,0.15,0.30],["-","--","-.",":"]):
        ns=[250,500,1000,2000]; vals=[SW[f"{n}|{e}|{r}"]["normal"] if SW[f"{n}|{e}|{r}"]["feasible"] else np.nan for n in ns]
        ax.plot(ns,vals,ls,marker="o",ms=2.5,color=col["normal"],lw=1,label=f"e={e:.2f}")
        vb=[SW[f"{n}|{e}|{r}"]["bernstein"] if SW[f"{n}|{e}|{r}"]["feasible"] else np.nan for n in ns]
        ax.plot(ns,vb,ls,marker="s",ms=2,color=col["bernstein"],lw=0.8)
    ax.plot(ns,[SW[f"{n}|0.15|{r}"]["rolling"] for n in ns],color=col["rolling"],lw=1.2,label="Rolling")
    ax.axhline(0,color="k",lw=0.5,ls=":"); ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(ns); ax.set_xticklabels([str(n) for n in ns])
    ax.set_title(lab[r],fontsize=7); ax.set_xlabel("Audit pool size")
axs[0].set_ylabel("Net value ×1,000"); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,frameon=False,fontsize=6,loc="upper center")
fig.tight_layout(rect=(0,0,1,0.86)); fig.savefig("../figures/fig4_sweep.pdf"); plt.close()
