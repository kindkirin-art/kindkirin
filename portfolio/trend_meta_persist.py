"""Does a bad trailing record of each P1 filter predict a bad future? Trailing vs forward spread
(mean log return while IN minus while OUT, annualized) and trailing vs forward filter-vs-hold, month-end snapshots."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import trend_meta as T
pd.set_option("display.width",250)
WIN={"TQQQ":[3,5],"GOLD_KRW":[5,10],"GOLD_USD":[5,10],"DBC":[5,10],"ETH":[1,2],"BTC_KRW":[1,2],"BTC_USD":[1,2]}
FWD={"TQQQ":3,"GOLD_KRW":5,"GOLD_USD":5,"DBC":5,"ETH":1,"BTC_KRW":1,"BTC_USD":1}
for name in T.ASSETS:
    b=T.build(name); r=np.log1p(T.to_ts(b['r'])); prev=T.to_ts(b['prev']); ppy=b['ppy']
    s=T.to_ts(b['strat']); bh=T.to_ts(b['bh'])
    me = r.resample('ME').last().index
    me = [r.index[r.index<=d][-1] for d in me]
    print(f"\n== {name}")
    for w in WIN[name]:
        n=int(w*ppy)
        rin=(r*prev).rolling(n).sum()/prev.rolling(n).sum()
        rout=(r*(1-prev)).rolling(n).sum()/(1-prev).rolling(n).sum()
        sp=(rin-rout)*ppy
        f=FWD[name]; nf=int(f*ppy)
        # forward spread over next f years
        fin=(r*prev)[::-1].rolling(nf).sum()[::-1].shift(-1)/prev[::-1].rolling(nf).sum()[::-1].shift(-1)
        fout=(r*(1-prev))[::-1].rolling(nf).sum()[::-1].shift(-1)/(1-prev)[::-1].rolling(nf).sum()[::-1].shift(-1)
        fsp=(fin-fout)*ppy
        rel=np.log(s/bh)
        fr=(rel.shift(-nf)-rel)/f
        tr=(rel-rel.shift(n))/w
        d=pd.DataFrame({"sp":sp,"fsp":fsp,"tr":tr,"fr":fr}).loc[me].dropna()
        cur=sp.dropna().iloc[-1]
        neg=d.sp<=0
        print(f" win {w}y: share of months spread<=0 {(sp.loc[me].dropna()<=0).mean():.0%}, now {cur:+.0%}/yr | fwd{f}y spread: after neg {d.fsp[neg].mean():+.0%} (n={neg.sum()}) vs pos {d.fsp[~neg].mean():+.0%}; corr(sp,fsp) {d.sp.corr(d.fsp):+.2f}; corr(trail REL, fwd REL) {d.tr.corr(d.fr):+.2f}; fwd REL/yr after neg {d.fr[neg].mean():+.1%} vs pos {d.fr[~neg].mean():+.1%}")
    # periods with neg 5y/10y spread
    w=WIN[name][-1]; n=int(w*ppy)
    rin=(r*prev).rolling(n).sum()/prev.rolling(n).sum(); rout=(r*(1-prev)).rolling(n).sum()/(1-prev).rolling(n).sum()
    sp=((rin-rout)*ppy).loc[me].dropna()
    negm=sp[sp<=0]
    if len(negm):
        g=(negm.index.to_series().diff()>pd.Timedelta(days=40)).cumsum()
        print("  neg spells (long win):", "; ".join(f"{x.index[0].date()}~{x.index[-1].date()} min {x.min():+.0%}" for _,x in negm.groupby(g)))
