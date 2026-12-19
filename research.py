"""Explainable market context, sourced catalysts and hypothetical risk scenarios."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

SECTORS = {
    "Memes": {"memes", "meme", "animal-memes"},
    "Exchange tokens": {"centralized-exchange", "centralized-exchange-token"},
    "AI / data": {"ai-big-data", "artificial-intelligence", "ai-aggregation", "ai-agents"},
    "Infrastructure": {"oracles", "interoperability", "cross-chain", "storage", "distributed-computing", "distributed-storage", "depin"},
    "Gaming / metaverse": {"gaming", "play-to-earn", "metaverse", "collectibles-nfts"},
    "DeFi": {"defi", "decentralized-exchange-dex-token", "derivatives", "lending-borowing", "yield-farming", "liquid-staking"},
    "Layer 2": {"layer-2"},
    "Layer 1": {"layer-1"},
    "Payments / store of value": {"payments", "medium-of-exchange", "store-of-value"},
    "Real-world assets": {"real-world-assets", "real-world-assets-protocols"},
}

def sector_for(tags):
    tokens = set(str(tags).lower().split("|"))
    return next((sector for sector, hints in SECTORS.items() if tokens & hints), "Other / unclassified")

def add_sectors(scored):
    d = scored.copy()
    d["sector"] = d.tags.map(sector_for)
    d.loc[d.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"]), "sector"] = "Bitcoin"
    return d

def cycle_snapshot(scored):
    """Snapshot rule, not forecast or true historical regime model."""
    d = scored[scored.eligible & ~scored.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"])]
    b = scored[scored.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"])]
    btc = b.iloc[0] if len(b)==1 else None
    r30 = float(btc.ret_30d) if btc is not None else np.nan
    r90 = float(btc.ret_90d) if btc is not None else np.nan
    positives = d.ret_90d.dropna()
    rel = d.rel_90d.dropna()
    breadth = (positives > 0).mean() if len(positives) else np.nan
    outrun = (rel > 0).mean() if len(rel) else np.nan
    if len(positives)<10 or not np.isfinite([r30,r90,breadth]).all(): state="Not enough evidence"
    elif r30>0 and r90>0 and breadth>=.60: state="Broad positive trend"
    elif r30<0 and r90<0 and breadth<=.40: state="Broad negative trend"
    else: state="Mixed / transitional"
    share = float(btc.market_cap/scored.market_cap.where(scored.market_cap>0).sum()) if btc is not None and scored.market_cap.where(scored.market_cap>0).sum()>0 else np.nan
    return dict(state=state,btc30=r30,btc90=r90,breadth=breadth,alt_outperformance=outrun,coverage=len(positives),eligible=len(d),sample_btc_share=share)

def sector_summary(scored):
    d = add_sectors(scored)
    d = d[d.eligible & ~d.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"])]
    rows=[]
    for sector,g in d.groupby("sector"):
        r=g.rel_90d.dropna()
        rows.append(dict(sector=sector,assets=len(g),relative_coverage=len(r),median_relative_90d=r.median(),share_beat_btc=(r>0).mean() if len(r) else np.nan,median_r90_pct=g.ret_90d.median(),median_score=g.opportunity_score.median(),market_cap_usd=g.market_cap.sum(min_count=1)))
    return pd.DataFrame(rows,columns=["sector","assets","relative_coverage","median_relative_90d","share_beat_btc","median_r90_pct","median_score","market_cap_usd"]).sort_values("median_relative_90d",ascending=False,na_position="last")

UNLOCK_COLUMNS=["asset_id","unlock_date","tokens_unlocked","source_url"]
def unlock_schedule(events, market, asof, horizon=90):
    """User-supplied verified event schedules; no assumption of zero for missing assets."""
    if set(UNLOCK_COLUMNS)-set(events): raise ValueError("CSV requires "+", ".join(UNLOCK_COLUMNS))
    d=events[UNLOCK_COLUMNS].copy()
    if len(d)>20000: raise ValueError("Limit 20,000 events.")
    d["asset_id"]=d.asset_id.astype(str).str.strip()
    d["unlock_date"]=pd.to_datetime(d.unlock_date,utc=True,errors="raise").dt.normalize()
    d["tokens_unlocked"]=pd.to_numeric(d.tokens_unlocked,errors="raise")
    valid_url=d.source_url.fillna("").map(lambda x:urlparse(str(x)).scheme=="https" and bool(urlparse(str(x)).netloc))
    if d.unlock_date.isna().any() or (~np.isfinite(d.tokens_unlocked)|(d.tokens_unlocked<=0)).any() or not valid_url.all() or d.duplicated(UNLOCK_COLUMNS).any():
        raise ValueError("Provide unique positive events with dates and HTTPS evidence URLs.")
    # Keep one verified amount per asset/date; users combine tranche amounts after verification.
    if d.duplicated(["asset_id","unlock_date"]).any(): raise ValueError("Combine multiple verified tranches on the same asset/date into one row to avoid double counting.")
    start=pd.Timestamp(asof).tz_convert("UTC").normalize()
    d=d[(d.unlock_date>=start)&(d.unlock_date<=start+pd.Timedelta(days=horizon))].copy()
    d=d.merge(market[["asset_id","symbol","circulating_supply","asof"]],on="asset_id",how="left",validate="many_to_one")
    d["pct_of_snapshot_circulating"]=d.tokens_unlocked/d.circulating_supply.where(d.circulating_supply>0)
    return d.sort_values("unlock_date")

FEEDS={"Cointelegraph":"https://cointelegraph.com/rss","CoinDesk":"https://www.coindesk.com/arc/outboundfeeds/rss/","Ethereum Foundation":"https://blog.ethereum.org/feed.xml","Decrypt":"https://decrypt.co/feed","The Block":"https://www.theblock.co/rss.xml","CryptoSlate":"https://cryptoslate.com/feed/","Bitcoin Magazine":"https://bitcoinmagazine.com/.rss/full/"}
def fetch_headlines():
    """Fixed public RSS feeds; title/link metadata only, concurrent with bounded requests."""
    from concurrent.futures import ThreadPoolExecutor
    def one(pair):
        source,url=pair;rows=[]
        try:
            with urlopen(Request(url,headers={"User-Agent":"CryptoResearchPortfolio/3.0","Accept":"application/rss+xml, application/xml, text/xml"}),timeout=10) as response:
                raw=response.read(5_000_001)
            if len(raw)>5_000_000 or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper(): raise ValueError("Unsupported RSS payload")
            root=ET.fromstring(raw)
            for item in root.findall(".//item")[:75]:
                title=" ".join((item.findtext("title") or "").split())[:400]
                link=(item.findtext("link") or "").strip()
                if not title or urlparse(link).scheme!="https" or not urlparse(link).netloc:continue
                try:published=parsedate_to_datetime(item.findtext("pubDate")).astimezone(timezone.utc).isoformat()
                except Exception:published=""
                rows.append(dict(source=source,published=published,headline=title,url=link))
            return rows,None
        except Exception as exc:return [],f"{source}: {type(exc).__name__}"
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(one,FEEDS.items()))
    rows=[row for rs,_ in out for row in rs];notices=[err for _,err in out if err]
    d=pd.DataFrame(rows,columns=["source","published","headline","url"]).drop_duplicates("url").sort_values("published",ascending=False)
    return d,notices

def search_headlines(headlines,query):
    q=query.strip()
    return headlines[headlines.headline.str.contains(q,case=False,regex=False,na=False)] if q else headlines

def research_basket(scored, n=10, sector_limit=3):
    """Illustrative equal-weight basket with sector count cap, never execution."""
    if n<1 or sector_limit<1: raise ValueError("Positive basket and sector sizes required.")
    d=add_sectors(scored).dropna(subset=["opportunity_score"])
    d=d[d.eligible & ~d.asset_id.isin(["1","DEMO-BTC","cg:bitcoin"])].sort_values("opportunity_score",ascending=False)
    chosen=[]; counts={}
    for i,r in d.iterrows():
        if counts.get(r.sector,0)>=sector_limit: continue
        chosen.append(i);counts[r.sector]=counts.get(r.sector,0)+1
        if len(chosen)==n: break
    out=d.loc[chosen,["asset_id","symbol","sector","opportunity_score"]].copy()
    out["weight"]=1/n
    # Unfilled allocation remains unallocated; does not increase exposure of selected assets.
    return out, 1-len(out)/n

def basket_scenario(basket,base_shock,sector,sector_extra):
    shock=np.where(basket.sector==sector,base_shock+sector_extra,base_shock)
    shock=np.maximum(shock,-1)
    return float((basket.weight*shock).sum())
