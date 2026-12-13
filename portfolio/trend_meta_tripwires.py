"""Candidate review tripwires (fixed thresholds from full history) and their current values.
A) trailing N-year filter-vs-hold (log of strategy/B&H change), full-history worst vs now
B) crash protection: in each B&H drawdown deeper than D, strategy drawdown / B&H drawdown over the same peak->trough
C) whipsaw streaks: longest run of consecutive losing sell->rebuy round trips, and the cumulative cost of that run"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, trend_meta as T
N={"TQQQ":5,"GOLD_KRW":10,"GOLD_USD":10,"DBC":10,"ETH":2,"BTC_KRW":2,"BTC_USD":2}
D={"TQQQ":.5,"GOLD_KRW":.2,"GOLD_USD":.2,"DBC":.25,"ETH":.5,"BTC_KRW":.5,"BTC_USD":.5}
out=[]
for name in T.ASSETS:
    b=T.build(name); s=T.to_ts(b['strat']); bh=T.to_ts(b['bh'])
    rel=np.log(s/bh); n=N[name]
    lag=rel.copy(); lag.index=lag.index+pd.DateOffset(years=n); lag=lag[~lag.index.duplicated(keep="last")]
    prior=lag.reindex(rel.index.union(lag.index)).ffill().reindex(rel.index)
    tr=(rel-prior).dropna()
    tr_ann=np.expm1(tr)  # strategy/B&H - 1 over N years
    # B: drawdown episodes
    dd=bh/bh.cummax()-1; eps=[]; i=0; idx=bh.index
    peak=bh.cummax()
    inep=False
    for t in idx:
        if not inep and dd[t]<=-D[name]:
            inep=True; p=bh.loc[:t].idxmax()
        if inep and bh[t]>=peak[p]:
            seg=bh.loc[p:t]; tr_=seg.idxmin()
            ss=s.loc[p:tr_]; eps.append((p.date(),tr_.date(),seg.min()/seg.iloc[0]-1,(ss/ss.cummax()-1).min())); inep=False
    if inep:
        seg=bh.loc[p:]; tr_=seg.idxmin(); ss=s.loc[p:tr_]
        eps.append((p.date(),"(open)",seg.min()/seg.iloc[0]-1,(ss/ss.cummax()-1).min()))
    ep=T.episodes(T.to_ts(b['px']),T.to_ts(b['h']),T.to_ts(b['cr'])); ep=ep[ep.sell>=s.index[0]].dropna(subset=['edge'])
    neg=(ep.edge<0).astype(int).values; best=0; run=0; cost=1; bestcost=1
    runs=[]
    for e_,ng in zip(ep.edge.values,neg):
        if ng: run+=1; cost*=1+e_
        else:
            runs.append((run,cost)); run=0; cost=1
    cur_run=(run,cost); runs.append((run,cost))
    mx=max(runs,key=lambda x:x[0]); mc=min(runs,key=lambda x:x[1])
    print(f"\n== {name}  A: {n}y filter/hold worst {tr_ann.min():+.0%} ({tr_ann.idxmin().date()}), 5th pct {tr_ann.quantile(.05):+.0%}, now {tr_ann.iloc[-1]:+.0%}")
    print(f"   C: longest whipsaw streak {mx[0]} (cost {mx[1]-1:+.0%}), costliest streak {mc[1]-1:+.0%}; current streak {cur_run[0]} ({cur_run[1]-1:+.0%})")
    print("   B: B&H DD > {:.0%} episodes (peak, trough, B&H DD, filter DD, ratio):".format(D[name]))
    for p,t,a,f in eps: print(f"      {p} -> {t}: {a:.0%} vs {f:.0%}  ratio {f/a:.2f}")
    out.append(dict(asset=name,N=n,A_worst=tr_ann.min(),A_worst_date=tr_ann.idxmin().date(),A_p5=tr_ann.quantile(.05),A_now=tr_ann.iloc[-1],
                    C_max_streak=mx[0],C_worst_cost=mc[1]-1,C_now=cur_run[0],B_max_ratio=max([f/a for _,_,a,f in eps]) if eps else np.nan,B_episodes=len(eps)))
pd.DataFrame(out).to_csv("trend_meta_tripwires.csv",index=False,float_format="%.4f")
