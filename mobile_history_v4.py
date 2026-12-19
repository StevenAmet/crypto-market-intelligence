"""Free, on-demand selected-asset research with explicit identity and coverage checks."""
from datetime import datetime,timezone
from urllib.parse import urlencode,quote
from urllib.request import Request,urlopen
import json
import numpy as np
import pandas as pd
CM="https://community-api.coinmetrics.io/v4"
CG="https://api.coingecko.com/api/v3"
def request_json(url,timeout=12,max_bytes=6_000_000):
    with urlopen(Request(url,headers={"Accept":"application/json","User-Agent":"CryptoResearchPortfolio/4.0"}),timeout=timeout) as r:
        raw=r.read(max_bytes+1)
        if len(raw)>max_bytes:raise ValueError("Provider response exceeded size limit")
        return json.loads(raw)

def norm(s):return " ".join(str(s).casefold().split())

def cm_identity(name,symbol):
    asset=str(symbol).lower().strip()
    if not asset.isalnum() or len(asset)>35:return None
    d=request_json(CM+"/reference-data/assets?"+urlencode({"assets":asset}))
    matches=[r for r in d.get("data",[]) if r.get("asset")==asset and norm(r.get("full_name"))==norm(name)]
    return asset if len(matches)==1 else None
def cg_catalog():
    return request_json(CG+"/coins/list?"+urlencode({"include_platform":"false"}))
def cg_identity(asset_id,name,symbol,catalog):
    if str(asset_id).startswith("cg:"):return str(asset_id)[3:],"Direct CoinGecko ID"
    matches=[r for r in catalog if norm(r.get("name"))==norm(name) and norm(r.get("symbol"))==norm(symbol)]
    if len(matches)!=1:return None,"No unique exact name + symbol match"
    return matches[0]["id"],"Unique exact name and symbol match; verify identity"

def cm_series(asset,metrics,days):
    start=(pd.Timestamp.now(tz="UTC").normalize()-pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    d=request_json(CM+"/timeseries/asset-metrics?"+urlencode({"assets":asset,"metrics":",".join(metrics),"frequency":"1d","start_time":start,"page_size":1000}))
    rows=d.get("data",[])
    if not rows or d.get("next_page_url") or any(r.get("asset")!=asset for r in rows):raise ValueError("Missing or incomplete historical series")
    x=pd.DataFrame(rows)
    x["date"]=pd.to_datetime(x.time,utc=True,format="mixed").dt.tz_convert(None).dt.normalize()
    for col in metrics:x[col]=pd.to_numeric(x[col],errors="coerce") if col in x else np.nan
    return x[["date"]+metrics].sort_values("date").drop_duplicates("date",keep=False).set_index("date").asfreq("D")

def history(asset_id,name,symbol,catalog_fn=cg_catalog):
    notices=[];now=pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
    try:
        asset=cm_identity(name,symbol)
        if asset:
            x=cm_series(asset,["PriceUSD"],410).rename(columns={"PriceUSD":"price"})
            x=x[x.index<now];x.price=x.price.where(x.price>0)
            if x.price.notna().sum()<20 or (now-x.price.last_valid_index()).days>7:raise ValueError("Insufficient or stale daily history")
            return x,{"provider":"Coin Metrics Community","id":asset,"identity":"Exact reference asset code and full name","source_url":"https://charts.coinmetrics.io/network-data/"},notices
    except Exception as exc:notices.append("Coin Metrics history: "+type(exc).__name__)
    try:
        catalog=[] if str(asset_id).startswith("cg:") else catalog_fn()
        cg,method=cg_identity(asset_id,name,symbol,catalog)
        if not cg:raise ValueError(method)
        data=request_json(CG+"/coins/"+quote(cg,safe="")+"/market_chart?"+urlencode({"vs_currency":"usd","days":365}))
        x=pd.DataFrame(data.get("prices",[]),columns=["ts","price"])
        if x.empty:raise ValueError("No price records")
        x["date"]=pd.to_datetime(x.ts,unit="ms",utc=True).dt.tz_convert(None)
        x.price=pd.to_numeric(x.price,errors="coerce").where(lambda v:v>0)
        # 365 day market_chart returns midnight UTC data plus potentially an intraday current observation.
        x=x[(x.date.dt.hour==0)&(x.date.dt.minute==0)&(x.date<now)].set_index("date")[["price"]].sort_index()
        x=x[~x.index.duplicated(keep=False)].asfreq("D")
        if x.price.notna().sum()<20 or (now-x.price.last_valid_index()).days>7:raise ValueError("Insufficient or stale daily history")
        return x,{"provider":"CoinGecko","id":cg,"identity":method,"source_url":"https://www.coingecko.com/en/coins/"+quote(cg,safe="")},notices
    except Exception as exc:notices.append("CoinGecko history: "+str(exc)[:120])
    return pd.DataFrame(columns=["price"]),{},notices

def indicators(history):
    d=history.copy();p=d.price
    d["SMA50"]=p.rolling(50,min_periods=50).mean()
    d["SMA200"]=p.rolling(200,min_periods=200).mean()
    delta=p.diff();up=delta.clip(lower=0).rolling(14,min_periods=14).mean();down=(-delta.clip(upper=0)).rolling(14,min_periods=14).mean()
    # Simple RSI rather than Wilder smoothing; flat series has no RSI signal.
    d["RSI14"]=(100-100/(1+up/down)).where((up+down)>0)
    d["volatility30"]=p.pct_change(fill_method=None).rolling(30,min_periods=30).std()*np.sqrt(365)
    d["drawdown90"]=p/p.rolling(90,min_periods=90).max()-1
    return d

def network_activity(name,symbol):
    """Activity measures for independently exact-matched Coin Metrics assets."""
    try:
        asset=cm_identity(name,symbol)
        if not asset:return pd.DataFrame(),{},["No exact Coin Metrics asset identity."]
        try:d=cm_series(asset,["AdrActCnt","TxCnt","FeeTotUSD"],75)
        except Exception:
            d=cm_series(asset,["AdrActCnt","TxCnt"],75)
            d["FeeTotUSD"]=np.nan
        today=pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
        d=d[d.index<today].where(lambda x:x>=0)
        valid=d.dropna(how="all")
        if valid.empty or (today-valid.index.max()).days>7:return pd.DataFrame(),{},["No sufficiently recent on-chain activity."]
        end=valid.index.max();d=d.loc[:end].asfreq("D")
        recent=d.loc[end-pd.Timedelta(days=29):end]
        prior=d.loc[end-pd.Timedelta(days=59):end-pd.Timedelta(days=30)]
        out={}
        for k in ["AdrActCnt","TxCnt","FeeTotUSD"]:
            if k not in d:continue
            a=recent[k].mean() if recent[k].count()>=24 else np.nan
            b=prior[k].mean() if prior[k].count()>=24 else np.nan
            out[k]={"mean":a,"change":a/b-1 if pd.notna(a) and pd.notna(b) and b>0 else np.nan,"days":int(recent[k].count())}
        return d,{"asset":asset,"end":str(end.date()),"metrics":out},[]
    except Exception as exc:return pd.DataFrame(),{},["Coin Metrics activity unavailable: "+type(exc).__name__]
