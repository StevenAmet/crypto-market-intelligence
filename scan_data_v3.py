"""Public data only. No credentials, payment plans, account or trading endpoints."""
from __future__ import annotations
import json
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from datetime import datetime,timezone
import numpy as np
import pandas as pd
CMC="https://pro-api.coinmarketcap.com/public-api/v3/cryptocurrency/listings/latest"
LLAMA="https://api.llama.fi/v2/chains"
REQUIRED=["asset_id","name","symbol","rank","price","market_cap","fdv","volume_24h","ret_7d","ret_30d","ret_90d","market_pairs","tags","asof","source"]

def get_json(url):
    with urlopen(Request(url,headers={"Accept":"application/json","User-Agent":"CryptoResearchPortfolio/1.0"}),timeout=20) as r:
        return json.load(r)

def parse_cmc(payload):
    rows=[]
    for item in payload.get("data",[]):
        q=item.get("quote",{})
        if isinstance(q,list): q=next((x for x in q if x.get("symbol")=="USD" or x.get("id")==2781),{})
        elif isinstance(q,dict): q=q.get("USD",{})
        tags=item.get("tags",[])
        tags="|".join(str(t.get("slug",t.get("name",""))) if isinstance(t,dict) else str(t) for t in tags)
        rows.append(dict(asset_id=str(item["id"]),name=item.get("name"),symbol=item.get("symbol"),
            rank=item.get("cmc_rank"),price=q.get("price"),market_cap=q.get("market_cap"),
            fdv=q.get("fully_diluted_market_cap"),volume_24h=q.get("volume_24h"),
            ret_7d=q.get("percent_change_7d"),ret_30d=q.get("percent_change_30d"),ret_90d=q.get("percent_change_90d"),
            market_pairs=item.get("num_market_pairs"),tags=tags,asof=q.get("last_updated") or item.get("last_updated"),
            source="CoinMarketCap",provider_tvl=q.get("tvl"),circulating_supply=item.get("circulating_supply"),
            total_supply=item.get("total_supply"),max_supply=item.get("max_supply")))
    if not rows: raise ValueError("No market listings returned; check provider status and rate limits.")
    return clean_market(pd.DataFrame(rows))

def fetch_market(limit=200):
    if not 1<=limit<=200: raise ValueError("Universe limit 1–200.")
    payload=get_json(CMC+"?"+urlencode({"start":1,"limit":limit,"convert":"USD","sort":"market_cap"}))
    return parse_cmc(payload).sort_values("rank").head(limit)

def clean_market(frame):
    missing=set(REQUIRED)-set(frame.columns)
    if missing: raise ValueError("Missing columns: "+", ".join(sorted(missing)))
    d=frame.copy()
    d["asset_id"]=d.asset_id.astype(str).str.strip()
    if d.empty or d.asset_id.eq("").any() or d.asset_id.duplicated().any(): raise ValueError("Provide unique asset IDs and one current snapshot.")
    d["asof"]=pd.to_datetime(d["asof"],errors="raise",utc=True,format="mixed")
    if d["asof"].isna().any(): raise ValueError("Missing quote timestamps.")
    for k in ["rank","price","market_cap","fdv","volume_24h","ret_7d","ret_30d","ret_90d","market_pairs","provider_tvl","circulating_supply","total_supply","max_supply"]:
        if k not in d: d[k]=np.nan
        d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d["tags"]=d.tags.fillna("").astype(str)
    return d

def chain_fundamentals(provider="cmc"):
    """Only direct provider-supplied CMC IDs, no fuzzy symbol joins."""
    rows=[]
    for x in get_json(LLAMA):
        key="cmcId" if provider=="cmc" else "gecko_id"
        if x.get(key) is not None:
            rows.append({"asset_id":str(x[key]) if provider=="cmc" else "cg:"+str(x[key]),"chain":x.get("name"),"chain_tvl_usd":x.get("tvl")})
    d=pd.DataFrame(rows,columns=["asset_id","chain","chain_tvl_usd"])
    # Do not sum TVL for multiple chains sharing a token.
    d=d[~d.asset_id.duplicated(keep=False)].copy()
    d["tvl_retrieved_at"]=datetime.now(timezone.utc).isoformat()
    return d

def demo_market():
    rng=np.random.default_rng(42);n=200
    cap=np.geomspace(8e11,1e8,n)
    price=np.exp(rng.uniform(-3,4,n))
    return clean_market(pd.DataFrame(dict(asset_id=["DEMO-BTC"]+[f"DEMO-{i:03d}" for i in range(1,n)],
        name=["Fictional benchmark"]+[f"Fictional token {i:03d}" for i in range(1,n)],
        symbol=["D-BTC"]+[f"D{i:03d}" for i in range(1,n)],rank=np.arange(1,n+1),price=price,
        market_cap=cap,fdv=cap/rng.uniform(.25,1,n),volume_24h=cap*rng.uniform(.001,.12,n),
        ret_7d=rng.normal(0,8,n),ret_30d=rng.normal(3,22,n),ret_90d=rng.normal(8,38,n),
        market_pairs=rng.integers(5,400,n),tags=[""]+["stablecoin" if i%31==0 else "wrapped-tokens" if i%37==0 else ["layer-1","layer-2","defi","ai-big-data","oracles","gaming","memes","centralized-exchange","payments","real-world-assets"][i%10] for i in range(1,n)],
        asof="2025-12-31T00:00:00Z",source="SYNTHETIC — not real market data")))

def demo_history():
    """Fictional daily panel to demonstrate the model; not evidence of real predictive ability."""
    rng=np.random.default_rng(43);dates=pd.date_range("2020-01-01","2025-12-31",freq="D")
    btc=rng.normal(.0005,.027,len(dates))
    rows=[pd.DataFrame({"date":dates,"asset_id":"DEMO-BTC","close":100*np.exp(np.cumsum(btc))})]
    for i in range(1,41):
        shocks=rng.normal(.0003,.035,len(dates))
        # Deliberately synthetic inter-asset dynamics; evaluation not a real-market backtest.
        x=(.6+i%9/20)*btc+shocks
        rows.append(pd.DataFrame({"date":dates,"asset_id":f"DEMO-{i:03d}","close":10*np.exp(np.cumsum(x))}))
    return pd.concat(rows,ignore_index=True)

def protocol_fundamentals(provider="cmc"):
    """Fetch free protocol TVL, 30-day fees and revenue, with exact provider IDs.
    Rows are protocols, not assets. Never sum multiple protocols mapped to one token.
    """
    base="https://api.llama.fi"
    protocols=get_json(base+"/protocols")
    key="cmcId" if provider=="cmc" else "gecko_id"
    p=pd.DataFrame([{"asset_id":str(x[key]) if provider=="cmc" else "cg:"+str(x[key]),"protocol_id":str(x["id"]),
                     "protocol":x.get("name"),"category":x.get("category"),"protocol_tvl_usd":x.get("tvl"),
                     "tvl_change_7d_pct":x.get("change_7d"),"website":x.get("url"),
                     "methodology":x.get("methodology")} for x in protocols
                    if x.get(key) is not None and x.get("id") is not None])
    if p.empty: raise ValueError("No direct selected-provider ID mappings in protocol feed.")
    p=p[~p.protocol_id.duplicated(keep=False)].copy()
    notices=[]
    for kind,col in [("dailyFees","fees_30d_usd"),("dailyRevenue","revenue_30d_usd")]:
        try:
            q=get_json(base+"/overview/fees?"+urlencode({"excludeTotalDataChart":"true","excludeTotalDataChartBreakdown":"true","dataType":kind}))
            r=pd.DataFrame([{"protocol_id":str(x["defillamaId"]),col:x.get("total30d")} for x in q.get("protocols",[]) if x.get("defillamaId") is not None],columns=["protocol_id",col])
            r=r[~r.protocol_id.duplicated(keep=False)]
            p=p.merge(r,on="protocol_id",how="left",validate="one_to_one")
        except Exception as exc:
            p[col]=np.nan
            notices.append(f"{kind} unavailable ({type(exc).__name__})")
    p["retrieved_at"]=datetime.now(timezone.utc).isoformat()
    return p,notices
