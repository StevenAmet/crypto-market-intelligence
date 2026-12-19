"""Current cross-sectional heuristic — not fitted or backtested."""
import numpy as np
import pandas as pd

def safe_ratio(a,b):
    return (a.where(a>=0)/b.where(b>0)).replace([np.inf,-np.inf],np.nan)

def rank_market(d,min_volume=1e6,window=90):
    d=d.copy()
    tags=d.tags.str.lower()
    # Tag-based filter; imperfect coverage, user must review assets.
    excluded=tags.str.contains(r"stablecoin|wrapped-token|wrapped-asset|liquid-staking|asset-backed|tokenized-stock",regex=True)
    stable=["USDT","USDC","DAI","USDE","USD1","FDUSD","USDS","TUSD","PYUSD","USDD","USDP","WBTC","WETH","STETH","WSTETH","XAUT","PAXG","USDE","USDY","USYC","EURC","PYUSD","USDT0","USDF","USDX","USX","USDG","SUSDE","BUIDL","USDM","TETH","CBBTC","LBTC","RETH","WEETH","WSTETH"]
    excluded |= d.symbol.str.upper().isin(stable)
    # Fallback listings may not have tags, so additionally catch identifiable names.
    excluded |= d.name.fillna("").str.contains(r"\b(?:stablecoin|wrapped|liquid staked|staked ether|tokenized stock)\b",case=False,regex=True)
    d["float_proxy"]=safe_ratio(d.market_cap,d.fdv).where(lambda x:x<=1.05).clip(upper=1)
    d["turnover_24h"]=safe_ratio(d.volume_24h,d.market_cap)
    d["eligible"]=(~excluded)&(d.price>0)&(d.market_cap>0)&(d.volume_24h>=min_volume)
    d["exclusion_reason"]=np.select([excluded,d.price.isna()|d.market_cap.isna()|(d.price<=0)|(d.market_cap<=0),d.volume_24h.isna()|(d.volume_24h<min_volume)],["Stable/wrapped/pegged tag or known symbol","Invalid or missing price/capitalisation","Volume below screen or missing"],default="")
    bench=d[d.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"])]
    for days in [7,30,90]:
        b=bench[f"ret_{days}d"].iloc[0] if len(bench)==1 else np.nan
        # Both percentages relative to a common denominator; exact relative return.
        d[f"rel_{days}d"]=(1+d[f"ret_{days}d"]/100)/(1+b/100)-1 if pd.notna(b) and b>-100 else np.nan
    # Require all fields for scores. Do not equate missing to zero.
    inputs=["rel_7d","rel_30d","turnover_24h","float_proxy"] if window==30 else ["rel_30d","rel_90d","turnover_24h","float_proxy"]
    scored=d.eligible&d[inputs].notna().all(axis=1)
    d["opportunity_score"]=np.nan
    for k in ["momentum_score","liquidity_score","float_score"]: d[k]=np.nan
    if scored.sum()>=5:
        r=d.loc[scored,inputs].rank(pct=True)*100
        d.loc[scored,"momentum_score"]=.4*r[inputs[0]]+.6*r[inputs[1]]
        d.loc[scored,"liquidity_score"]=r.turnover_24h
        d.loc[scored,"float_score"]=r.float_proxy
        d.loc[scored,"opportunity_score"]=.5*d.loc[scored,"momentum_score"]+.25*r.turnover_24h+.25*r.float_proxy
    d["risk_flag"]=np.select([d.float_proxy<.5,d.float_proxy.isna()],["High FDV / circulating value gap","FDV proxy unavailable"],default="Review unlocks separately")
    return d.sort_values(["opportunity_score","rank"],ascending=[False,True],na_position="last")
