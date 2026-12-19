"""Deterministic, educational technical research report from completed daily USD prices.

Levels are close-based references, not intraday highs/lows or executable orders.
The report and alignment votes are not trained or backtested entry/exit signals.
"""
import numpy as np
import pandas as pd
from urllib.parse import quote,urlencode
from mobile_history_v4 import CG,request_json,cg_identity,cg_catalog

def clean_prices(history):
    if history.empty:return pd.Series(dtype=float,index=pd.DatetimeIndex([],name="date"))
    p=pd.to_numeric(history["price"],errors="coerce").copy()
    p.index=pd.to_datetime(p.index,utc=True).tz_convert(None).normalize()
    p.index.name="date"
    p=p[~p.index.duplicated(keep=False)].sort_index().asfreq("D")
    p=p.where(np.isfinite(p)&(p>0))
    end=p.last_valid_index()
    return p.loc[:end] if end is not None else p.iloc[:0]

def enriched_indicators(history):
    p=clean_prices(history);z=pd.DataFrame({"price":p})
    for n in (50,100,200):z["SMA"+str(n)]=p.rolling(n,min_periods=n).mean()
    delta=p.diff(); up=delta.clip(lower=0).rolling(14,min_periods=14).mean();down=(-delta.clip(upper=0)).rolling(14,min_periods=14).mean()
    z["RSI14"]=(100*up/(up+down)).where((up+down)>0)
    z["volatility30"]=p.pct_change(fill_method=None).rolling(30,min_periods=30).std()*np.sqrt(365)
    z["drawdown90"]=p/p.rolling(90,min_periods=90).max()-1
    z["BBmid"]=p.rolling(20,min_periods=20).mean()
    std=p.rolling(20,min_periods=20).std(ddof=0)
    z["BBupper"]=z.BBmid+2*std;z["BBlower"]=z.BBmid-2*std
    # Restart EMAs after any missing day: no forward-filling or stale signal.
    valid=p.notna();run=(~valid).cumsum()
    for col in ("MACD","MACDsignal","MACDhist"):z[col]=np.nan
    for _,v in p[valid].groupby(run[valid]):
        m=v.ewm(span=12,adjust=False,min_periods=12).mean()-v.ewm(span=26,adjust=False,min_periods=26).mean()
        signal=m.ewm(span=9,adjust=False,min_periods=9).mean()
        z.loc[v.index,"MACD"]=m;z.loc[v.index,"MACDsignal"]=signal;z.loc[v.index,"MACDhist"]=m-signal
    return z

def _period_closes(p,freq):
    # Only use scheduled period-end observations; partial weeks/months are excluded.
    ends=p.index.to_period(freq).end_time.normalize()
    return p[p.index==ends].asfreq("W-SUN" if freq=="W-SUN" else "ME")

def trend_signal(p,n):
    if len(p)<n+1:return {"direction":"Unavailable","date":None,"close":np.nan,"average":np.nan,"window":n}
    a=p.rolling(n,min_periods=n).mean();close=p.iloc[-1];mean=a.iloc[-1];prev=a.iloc[-2]
    if not all(np.isfinite(x) for x in (close,mean,prev)):direction="Unavailable"
    elif close>mean and mean>prev:direction="Rising"
    elif close<mean and mean<prev:direction="Falling"
    else:direction="Mixed"
    return {"direction":direction,"date":p.index[-1],"close":close,"average":mean,"window":n}

def timeframe_chart(p,frequency):
    """Completed period-end closes and their own trend average (no partial bars)."""
    if frequency=="Weekly":q=_period_closes(p,"W-SUN");n=8
    elif frequency=="Monthly":q=_period_closes(p,"M");n=6
    elif frequency=="Daily":q=p;n=20
    else:raise ValueError("Invalid chart timeframe")
    return pd.DataFrame({"price":q,"period_average":q.rolling(n,min_periods=n).mean()})

def timeframe_trends(p):
    return {"Daily":trend_signal(p,20),"Weekly":trend_signal(_period_closes(p,"W-SUN"),8),"Monthly":trend_signal(_period_closes(p,"M"),6)}

def swing_points(p,lookback=180,span=3):
    q=p.tail(lookback)
    out=[]
    for i in range(span,len(q)-span):
        w=q.iloc[i-span:i+span+1]
        if w.isna().any():continue
        v=q.iloc[i]
        # Only strictly unique pivot extremes, confirmed by bars on both sides.
        if v==w.max() and (w==v).sum()==1:out.append({"date":q.index[i],"price":float(v),"kind":"high"})
        if v==w.min() and (w==v).sum()==1:out.append({"date":q.index[i],"price":float(v),"kind":"low"})
    return out

def price_levels(p,pivots):
    if p.empty:return {"support":[],"resistance":[]}
    last=float(p.iloc[-1]);candidates=[]
    for k in pivots:
        candidates.append({"price":k["price"],"source":f"Swing {k['kind']} · {k['date']:%d %b}","date":k["date"]})
    for n in (20,60,90,180):
        prior=p.iloc[-n-1:-1]
        if len(prior)!=n or prior.isna().any():continue
        for label,idx in (("low",prior.idxmin()),("high",prior.idxmax())):
            candidates.append({"price":float(prior.loc[idx]),"source":f"Prior {n}d {label} · {idx:%d %b}","date":idx})
    result={}
    for side in ("support","resistance"):
        # Ignore levels within 0.2% of completed close; merge nearby references (0.75%).
        c=[x for x in candidates if (x["price"]<last*.998 if side=="support" else x["price"]>last*1.002)]
        c.sort(key=lambda x:abs(np.log(x["price"]/last)))
        selected=[]
        for x in c:
            if all(abs(np.log(x["price"]/y["price"]))>.0075 for y in selected):
                selected.append(x)
            if len(selected)==3:break
        result[side]=selected
    return result

def chart_pattern(p,pivots):
    last=float(p.iloc[-1])
    prior=p.iloc[-21:-1]
    if len(prior)==20 and prior.notna().all():
        if last>prior.max():return ("20-day closing breakout","The latest completed close exceeds every preceding 20-day close.")
        if last<prior.min():return ("20-day closing breakdown","The latest completed close falls below every preceding 20-day close.")
    recent=[x for x in pivots if x["date"]>=p.index[-1]-pd.Timedelta(days=60)]
    for kind,other,title in [("high","low","double top"),("low","high","double bottom")]:
        xx=[x for x in recent if x["kind"]==kind]
        if len(xx)<2:continue
        a,b=xx[-2:]
        if (b["date"]-a["date"]).days<7 or abs(a["price"]/b["price"]-1)>.02:continue
        middle=[x["price"] for x in recent if x["kind"]==other and a["date"]<x["date"]<b["date"]]
        if not middle:continue
        if kind=="high":
            neck=min(middle)
            if neck>min(a["price"],b["price"])*.97 or last>max(a["price"],b["price"])*1.02:continue
            confirmed=last<neck
        else:
            neck=max(middle)
            if neck<max(a["price"],b["price"])*1.03 or last<min(a["price"],b["price"])*.98:continue
            confirmed=last>neck
        return (f"Possible {title}"+(" · neckline crossed" if confirmed else " · unconfirmed"),f"Two recent confirmed swing {kind}s within 2%, separated by a retracement of at least 3%. Neckline reference: {neck:.8g} USD. Not a validated predictive pattern.")
    highs=[x["price"] for x in recent if x["kind"]=="high"];lows=[x["price"] for x in recent if x["kind"]=="low"]
    if len(highs)>=2 and len(lows)>=2:
        if highs[-1]>highs[-2]*1.01 and lows[-1]>lows[-2]*1.01:return ("Higher highs and lows","The last two confirmed swing highs and lows each rose by more than 1%.")
        if highs[-1]<highs[-2]*.99 and lows[-1]<lows[-2]*.99:return ("Lower highs and lows","The last two confirmed swing highs and lows each fell by more than 1%.")
    if len(prior)==20 and prior.notna().all() and prior.max()/prior.min()-1<.10:return ("Tight 20-day close range","The previous 20 completed daily closes span less than 10%; breakout direction is unknown.")
    return ("No clear rule-based pattern","No supported pattern was detected using the available daily closes.")

def fibonacci(p,n=90):
    q=p.tail(n)
    if len(q)!=n or q.isna().any() or q.max()<=q.min():return None
    low,high=float(q.min()),float(q.max());lo,hi=q.idxmin(),q.idxmax()
    up=lo<hi
    start,end=(low,high) if up else (high,low)
    return {"direction":"Upswing" if up else "Downswing","start":start,"end":end,"start_date":lo if up else hi,"end_date":hi if up else lo,"levels":[(v,end+(start-end)*v) for v in (.236,.382,.5,.618,.786)]}

def directional_alignment(trends,latest):
    signals={k:(1 if v["direction"]=="Rising" else -1 if v["direction"]=="Falling" else 0 if v["direction"]=="Mixed" else None) for k,v in trends.items()}
    for n in (50,100,200):
        ma=latest["SMA"+str(n)];signals[f"SMA {n}"]=int(np.sign(latest.price-ma)) if pd.notna(ma) else None
    hist=latest.MACDhist;signals["MACD"]=int(np.sign(hist)) if pd.notna(hist) else None
    n=sum(v is not None for v in signals.values());bull=sum(v==1 for v in signals.values());bear=sum(v==-1 for v in signals.values())
    net=(bull-bear)/n if n else 0
    stance="Insufficient data" if n<5 else "Strong bullish alignment" if net>=.71 else "Bullish alignment" if net>=.29 else "Strong bearish alignment" if net<=-.71 else "Bearish alignment" if net<=-.29 else "Mixed alignment"
    return {"stance":stance,"up":bull,"down":bear,"neutral":n-bull-bear,"available":n,"signals":signals}

def technical_report(history):
    z=enriched_indicators(history)
    if z.empty:return None
    p=z.price;trends=timeframe_trends(p);pivots=swing_points(p)
    return {"history":z,"latest":z.iloc[-1],"trends":trends,"levels":price_levels(p,pivots),"pattern":chart_pattern(p,pivots),"fib":fibonacci(p),"alignment":directional_alignment(trends,z.iloc[-1])}

def scenario(report,style):
    """Illustrative long-only reference scenarios, no implied optimal trade."""
    if style not in ("Pullback and reclaim","Breakout and retest"):raise ValueError("Unknown scenario type")
    lev=report["levels"];latest=report["latest"]
    base=lev["support"] if style=="Pullback and reclaim" else lev["resistance"]
    if not base:return {"reason":"No observed reference level for this scenario."}
    entry=base[0]["price"]
    sigma=latest.volatility30/np.sqrt(365)
    if not np.isfinite(sigma) or sigma<=0 or 1.5*sigma>=.5:return {"reason":"Insufficient or extreme observed volatility to define a usable reference stop."}
    stop=entry*(1-1.5*sigma)
    refs=[x for x in lev["resistance"] if x["price"]>entry*1.002]
    target=refs[0]["price"] if refs else np.nan
    risk=entry-stop
    return {"entry":entry,"stop":stop,"target":target,"risk_pct":risk/entry,"rr":(target-entry)/risk if np.isfinite(target) else np.nan,
        "two_r":entry+2*risk,"trigger":"A future test of the support reference followed by a completed close back above it." if style=="Pullback and reclaim" else "A future completed close above resistance, followed by a retest and a close holding above it.",
        "entry_source":base[0]["source"],"target_source":refs[0]["source"] if refs else None}

def parse_market_volume(payload,today):
    def series(rows,name,positive=False):
        if not rows:return pd.Series(dtype=float,name=name,index=pd.DatetimeIndex([],name="date"))
        d=pd.DataFrame(rows,columns=["ts",name]);d["date"]=pd.to_datetime(d.ts,unit="ms",utc=True,errors="coerce").dt.tz_convert(None)
        x=pd.to_numeric(d[name],errors="coerce")
        d[name]=x.where(np.isfinite(x)&(x>0 if positive else x>=0))
        d=d[(d.date.dt.hour==0)&(d.date.dt.minute==0)&(d.date.dt.second==0)&(d.date.dt.microsecond==0)&(d.date<today)].set_index("date").sort_index()
        return d.loc[~d.index.duplicated(keep=False),name]
    v=series(payload.get("total_volumes",[]),"volume");p=series(payload.get("prices",[]),"price",True)
    if v.empty:return pd.DataFrame(columns=["volume","price"])
    return pd.concat([v,p],axis=1).sort_index().asfreq("D")

def volume_history(asset_id,name,symbol,catalog_fn=cg_catalog):
    try:
        catalog=[] if str(asset_id).startswith("cg:") else catalog_fn()
        cg,method=cg_identity(asset_id,name,symbol,catalog)
        if not cg:raise ValueError(method)
        payload=request_json(CG+"/coins/"+quote(cg,safe="")+"/market_chart?"+urlencode({"vs_currency":"usd","days":365}),timeout=12)
        today=pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
        v=parse_market_volume(payload,today)
        end=v.volume.last_valid_index() if not v.empty else None
        if end is None or (today-end).days>7:raise ValueError("No recent daily 24h-volume observations")
        return v.loc[:end],{"provider":"CoinGecko","identity":method,"end":str(end.date())},[]
    except Exception as exc:return pd.DataFrame(columns=["volume","price"]),{},["Historical volume unavailable: "+type(exc).__name__]

def volume_summary(data,anchor):
    if data.empty:return None
    d=data.loc[:anchor].asfreq("D")
    if len(d)<14:return None
    end=d.index[-1]
    recent=d.volume.iloc[-7:];prior=d.volume.iloc[-14:-7]
    if recent.isna().any() or prior.isna().any() or prior.mean()<=0:return None
    change=recent.mean()/prior.mean()-1
    # Volume and price comparison from the same provider/timestamps.
    p=d.price
    move=p.iloc[-1]/p.iloc[-8]-1 if pd.notna(p.iloc[-1]) and pd.notna(p.iloc[-8]) and p.iloc[-8]>0 else np.nan
    if change>.10:
        note="Reported turnover rose by more than 10%; "+("price also rose." if pd.notna(move) and move>0 else "price fell." if pd.notna(move) and move<0 else "price direction is mixed or unavailable.")
    elif change<-.10:note="Reported turnover fell by more than 10%; participation may be weaker."
    else:note="Reported turnover changed by no more than 10%."
    return {"date":end,"recent":float(recent.mean()),"change":float(change),"price_change":move,"note":note}
