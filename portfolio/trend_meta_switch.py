"""Year-end meta rules: if the filter did worse than buy&hold over the trailing N years, next year either
hold the asset without the filter (B&H) or drop it (cash). Also 'unprecedented' version: trailing N-year
filter-vs-hold below the worst value seen so far (expanding, no look-ahead). Compared with always-filter."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, trend_meta as T
pd.set_option("display.width",250)
NS={"TQQQ":[3,5],"GOLD_KRW":[3,5,10],"GOLD_USD":[3,5,10],"DBC":[3,5,10],"ETH":[1,2],"BTC_KRW":[1,2],"BTC_USD":[1,2]}
rows=[]
for name in T.ASSETS:
    b=T.build(name); ppy=b['ppy']
    s=T.to_ts(b['strat']); bh=T.to_ts(b['bh']); cr=T.to_ts(b['cr'])
    rs=s.pct_change().fillna(0); rb=bh.pct_change().fillna(0)
    ye=[d for d in s.resample('YE').last().index]
    ye=[s.index[s.index<=d][-1] for d in ye]
    rel=np.log(s/bh)
    for N in NS[name]:
        for mode in ["lost","unprec"]:
            for alt in ["hold","cash"]:
                state=pd.Series(0,index=s.index)  # 1 = meta says trend dead -> alt
                worst=np.inf; fired=[]
                for i,d in enumerate(ye):
                    j=[x for x in ye if x<=d - pd.DateOffset(years=N)+pd.Timedelta(days=5)]
                    if not j: continue
                    v=rel[d]-rel[j[-1]]
                    if mode=="lost": dead = v < -1e-4  # ties (filter in the whole time) are not losses
                    else:
                        dead = v<worst if worst<np.inf else False
                        worst=min(worst,v)
                    nxt=ye[i+1] if i+1<len(ye) else s.index[-1]+pd.Timedelta(days=1)
                    state[(s.index>d)&(s.index<=nxt)]=int(dead)
                    if dead: fired.append(d.year)
                ra = rb if alt=="hold" else cr
                r=np.where(state==1, ra, rs)
                eq=pd.Series((1+r).cumprod(),index=s.index)
                start=ye[0]+pd.DateOffset(years=N)
                e=eq.loc[start:]; f=s.loc[start:]; h=bh.loc[start:]
                yrs=(e.index[-1]-e.index[0]).days/365.25
                c=lambda x:(x.iloc[-1]/x.iloc[0])**(1/yrs)-1; m=lambda x:(x/x.cummax()-1).min()
                rows.append(dict(asset=name,N=N,mode=mode,alt=alt,start=start.year,fired=len(fired),years=", ".join(map(str,fired[-6:])) if mode=="unprec" else f"{state.loc[start:].mean():.0%} of time",
                                 meta_CAGR=c(e),filter_CAGR=c(f),hold_CAGR=c(h),meta_MDD=m(e),filter_MDD=m(f),hold_MDD=m(h)))
df=pd.DataFrame(rows)
fm={c:"{:.1%}".format for c in df.columns if "CAGR" in c or "MDD" in c}
print(df.to_string(formatters=fm))
df.to_csv("trend_meta_switch.csv",index=False,float_format="%.4f")
