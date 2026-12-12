"""Block bootstrap (182-day blocks, 400 x 8y) of ETH daily returns 2017-09~ for low-turnover ETH rules vs SMA20 2%."""
import sys; sys.argv=sys.argv[:1]
import numpy as np, pandas as pd
import eth_test as E
from eth_lowturn_test import held
r=E.ETH.pct_change().dropna().values
cash=float(E.CASH.loc["2018":].mean())
rng=np.random.default_rng(7)
RULES={"sma20 2%":dict(n=20,bb=.02,bs=.02),"sma30 5%":dict(n=30,bb=.05,bs=.05),"sma30 3%":dict(n=30,bb=.03,bs=.03),"sma30 4%":dict(n=30,bb=.04,bs=.04),"sma30 7%":dict(n=30,bb=.07,bs=.07),"sma20 5%":dict(n=20,bb=.05,bs=.05),"sma40 4%":dict(n=40,bb=.04,bs=.04),"sma40 5%":dict(n=40,bb=.05,bs=.05),"sma30 5% k2":dict(n=30,bb=.05,bs=.05,kb=2,ks=2),"sma30 5% k3":dict(n=30,bb=.05,bs=.05,kb=3,ks=3),"sma20 2% min30d":dict(n=20,minhold=30)}
L=365*8;B=182
res={k:[] for k in RULES}; wins={k:[] for k in RULES}
for it in range(400):
    idx=np.concatenate([np.arange(s,s+B) for s in rng.integers(0,len(r)-B,L//B+1)])[:L]
    px=pd.Series(np.cumprod(1+r[idx]),index=pd.date_range("2000-01-01",periods=L))
    out={}
    for k,ru in RULES.items():
        h=held(px,**ru).values; prev=np.r_[h[0],h[:-1]]
        d=r[idx]*prev+(1-prev)*cash-(h!=prev)*E.FEE
        d=d[200:]
        eq=np.cumprod(1+d); yrs=len(d)/365
        out[k]=(eq[-1]**(1/yrs)-1,(eq/np.maximum.accumulate(eq)-1).min(),d.mean()/d.std()*365**.5,(np.diff(h[200:])!=0).sum()/yrs)
        res[k].append(out[k])
    for k in RULES: wins[k].append(out[k][2]>out["sma20 2%"][2])
for k in RULES:
    a=np.array(res[k]); print(f"{k:16s} CAGR med {np.median(a[:,0]):.2f} MDD med {np.median(a[:,1]):.2f} Sh med {np.median(a[:,2]):.2f} p10 {np.percentile(a[:,2],10):.2f} trades {a[:,3].mean():.1f}  Sh>cur {np.mean(wins[k]):.0%}")
