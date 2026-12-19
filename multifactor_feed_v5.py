"""Bounded free Coin Metrics data collector for live multifactor features.
Only unique exact reference asset code plus full-name matches; no fuzzy symbols.
Requests grouped by advertised metric availability; no paid or synthetic fallback.
"""
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from datetime import datetime,timezone
import time
import pandas as pd
import numpy as np
from mobile_history_v4 import request_json,CM,norm
from multifactor_v5 import METRICS,FULL_COLS,daily_frame,features

def identity_map(universe,reference,price_assets):
    catalog=defaultdict(list)
    for r in reference:
        catalog[str(r["asset"])].append(norm(r.get("full_name","")))
    pairs=[]
    for r in universe.itertuples():
        asset=str(r.symbol).strip().lower()
        if asset in price_assets and catalog.get(asset)==[norm(r.name)]:
            pairs.append((str(r.asset_id),asset))
    count=Counter(a for _,a in pairs)
    return {aid:a for aid,a in pairs if count[a]==1}

def catalog():
    m=request_json(CM+"/catalog/metrics?"+urlencode({"metrics":",".join(METRICS)}),timeout=15)
    a=request_json(CM+"/reference-data/assets?"+urlencode({"page_size":10000}),timeout=15)
    if a.get("next_page_url") or m.get("next_page_url"):raise ValueError("Incomplete Coin Metrics metadata")
    coverage={r["metric"]:set(next((f.get("assets",[]) for f in r.get("frequencies",[]) if f["frequency"]=="1d"),[])) for r in m["data"]}
    return a["data"],coverage

def daily_batch(assets,cols,start,end):
    payload=request_json(CM+"/timeseries/asset-metrics?"+urlencode({"assets":",".join(assets),"metrics":",".join(cols),"frequency":"1d","start_time":start,"end_time":end,"page_size":10000}),timeout=20,max_bytes=5_000_000)
    if payload.get("next_page_url"):raise ValueError("Incomplete daily batch")
    records=defaultdict(list)
    for r in payload.get("data",[]):
        if r.get("asset") not in assets:raise ValueError("Unexpected provider identity")
        records[r["asset"]].append(r)
    return {a:daily_frame(rows) for a,rows in records.items() if rows}

def collect_live(universe):
    """Use one common, recent, completed daily anchor and lag network inputs."""
    notes=[]
    ref,cov=catalog()
    universe=universe[universe.eligible|universe.asset_id.isin(["1","cg:bitcoin"])]
    ids=identity_map(universe,ref,cov.get("PriceUSD",set()))
    btc_ids=[k for k,a in ids.items() if a=="btc" and k in ("1","cg:bitcoin")]
    if len(btc_ids)!=1:raise ValueError("Unique canonical BTC data match unavailable")
    today=pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()
    start=(today-pd.Timedelta(days=410)).strftime("%Y-%m-%d")
    end=(today-pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    # Shared request groups; no individual asset calls when free coverage absent.
    groups=defaultdict(list)
    for asset in ids.values():
        cols=tuple(m for m in METRICS if asset in cov.get(m,set()))
        if "PriceUSD" in cols:groups[cols].append(asset)
    jobs=[(aa[i:i+8],cols) for cols,aa in groups.items() for i in range(0,len(aa),8)]
    frames={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[]
        for assets,cols in jobs:
            futures.append((assets,pool.submit(daily_batch,assets,cols,start,end)))
            time.sleep(.8)
        for assets,future in futures:
            try:frames.update(future.result())
            except Exception as exc:notes.append(f"Daily data unavailable for {len(assets)} verified coins ({type(exc).__name__}).")
    if "btc" not in frames:raise ValueError("Benchmark daily data unavailable")
    btc=frames["btc"].PriceUSD
    anchor=btc.last_valid_index()
    if anchor is None or anchor>=today or (today-anchor).days>7:raise ValueError("Stale daily benchmark")
    out=[]
    for aid,asset in ids.items():
        if asset=="btc" or aid in btc_ids or asset not in frames:continue
        d=frames[asset].loc[:anchor]
        if d.empty or anchor not in d.index or pd.isna(d.loc[anchor,"PriceUSD"]):continue
        row=features(d,btc).loc[anchor].to_dict()
        row.update(asset_id=aid,cm_asset=asset,feature_date=anchor)
        out.append(row)
    data=pd.DataFrame(out,columns=["asset_id","cm_asset","feature_date"]+FULL_COLS)
    eligible_count=int((universe.eligible&~universe.asset_id.isin(btc_ids)).sum())
    return data,{"anchor":str(anchor.date()),"eligible":eligible_count,"verified_matches":len(ids)-1,"history_rows":len(data),"notices":notes}
