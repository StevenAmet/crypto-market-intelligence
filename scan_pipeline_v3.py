"""One-click public-market research scan. No paid fallback, no prediction of absolute returns."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from urllib.parse import urlencode
from urllib.error import HTTPError
import re
import time
import numpy as np
import pandas as pd
from scan_data_v3 import fetch_market,get_json,clean_market,chain_fundamentals,protocol_fundamentals
from scan_screen_v3 import rank_market
from scan_research_v3 import add_sectors,fetch_headlines
from live_model import predict,MODEL_NAMES

def gecko_market():
    url="https://api.coingecko.com/api/v3/coins/markets?"+urlencode({"vs_currency":"usd","order":"market_cap_desc","per_page":200,"page":1,"sparkline":"false","price_change_percentage":"7d,30d"})
    rows=[]
    for x in get_json(url):
        rows.append(dict(asset_id="cg:"+x["id"],name=x["name"],symbol=x["symbol"].upper(),rank=x.get("market_cap_rank"),price=x.get("current_price"),market_cap=x.get("market_cap"),fdv=x.get("fully_diluted_valuation"),volume_24h=x.get("total_volume"),ret_7d=x.get("price_change_percentage_7d_in_currency"),ret_30d=x.get("price_change_percentage_30d_in_currency"),ret_90d=np.nan,market_pairs=np.nan,tags="",asof=x["last_updated"],source="CoinGecko (fallback)",circulating_supply=x.get("circulating_supply"),total_supply=x.get("total_supply"),max_supply=x.get("max_supply")))
    return clean_market(pd.DataFrame(rows)).sort_values("rank")

def validate_market(d):
    if len(d)<50:raise ValueError(f"Only {len(d)} listings returned; insufficient universe")
    if len(d[d.asset_id.isin(["1","cg:bitcoin"])])!=1: raise ValueError("Bitcoin benchmark unavailable")
    age=(pd.Timestamp.now(tz="UTC")-d["asof"].median()).total_seconds()/3600
    if age>48 or age< -24:raise ValueError(f"Invalid/stale market quote timestamps (median age {age:.1f}h)")
    return d

def markets():
    try:
        try: d=fetch_market(200)
        except HTTPError as exc:
            if exc.code!=429:raise
            try: delay=float(exc.headers.get("Retry-After","2")) if exc.headers else 2
            except ValueError: delay=2
            if delay>5:raise
            time.sleep(max(2,delay));d=fetch_market(200)
        return validate_market(d),[]
    except Exception as exc:
        notice=f"CoinMarketCap unavailable: {type(exc).__name__}: {str(exc)[:180]}"
        try:return validate_market(gecko_market()),[notice,"Using CoinGecko's independently ranked universe; 7/30-day model, sector tags unavailable; DeFi joins use exact CoinGecko IDs."]
        except Exception as second:raise RuntimeError(f"{notice}. CoinGecko fallback also unavailable: {type(second).__name__}: {str(second)[:180]}. Try again later; no synthetic data substituted.") from second

def enrich(is_cmc):
    # Source failures do not replace missing evidence or make it zero.
    results={};notices=[]
    calls={"news":fetch_headlines}
    provider="cmc" if is_cmc else "gecko"
    calls.update(protocol=lambda:protocol_fundamentals(provider),chains=lambda:chain_fundamentals(provider))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={k:pool.submit(v) for k,v in calls.items()}
        for k,f in futures.items():
            try:
                r=f.result()
                if k in ["news","protocol"]:
                    results[k],errors=r;notices.extend(errors)
                else:results[k]=r
            except Exception as exc:notices.append(f"{k} unavailable: {type(exc).__name__}: {str(exc)[:100]}")
    return results,notices

COMMON_NAMES={"near","flow","one","base","optimism","render","world","sei","apt","beam","core","story","movement","internet computer","official trump","trump","pepe","bonk","dog","not","safe","saga","gas","blur","ocean","quant","dash","mantra","plasma","a","b","memecoin","virtual","mantle","s","ar","ai","ton","pi","gala","zora","abstract","streamr","reserve rights"}
AMBIG_SYMBOLS={"ONE","NEAR","FLOW","TON","GAS","LINK","UNI","COMP","OP","ARB","DOT","ICP","TRUMP","SUI","SEI","APT","INJ","FIL","AI","ID","MOVE","CORE","W","S","A","B","PI","DASH","ONDO","X","ETHW","HYPE","FTN","KAS","SOL","SAND","WIF","FET","ENA","ATOM","NEO","MKR","STX"}
ALIASES={"1":["bitcoin","BTC"],"1027":["ethereum","ETH"],"1958":["tron","TRX","tron network"],"cg:tron":["tron","TRX","tron network"],"52":["XRP","Ripple"],"5426":["solana","SOL"],"1975":["chainlink"],"74":["dogecoin","DOGE"],"1839":["BNB","binance coin"],"2010":["cardano","ADA"],"5805":["avalanche","AVAX"]}
TOPICS={
"Adoption / partnerships":r"\b(adoption|integrat\w*|partner\w*|payments?|launch\w*|deploy\w*|institution\w*)\b",
"Regulation / legal":r"\b(regulat\w*|sec|lawsuit|court|approval\w*|license|legal|ban\w*)\b",
"Network / development":r"\b(upgrade\w*|mainnet|testnet|protocol|network|developers?|roadmap)\b",
"Security / legal risk":r"\b(hack\w*|exploit\w*|breach\w*|fraud|theft|attack\w*|lawsuit|investigat\w*)\b",
"Supply / economics":r"\b(unlock\w*|burn\w*|supply|fees?|revenue|tvl|staking|issuance|tokenomics)\b",
"Price / market":r"\b(price|rally|selloff|sell-off|surge\w*|drop\w*|market|etf|fund)\b"}

def match_news(d,headlines,asof):
    cols=["asset_id","source","published","headline","topic","url"]
    if headlines is None or headlines.empty:return pd.DataFrame(columns=cols)
    h=headlines.copy()
    h["published"]=pd.to_datetime(h.published,errors="coerce",utc=True,format="mixed")
    newest=pd.Timestamp(asof)
    h=h[(h.published>=newest-pd.Timedelta(days=30))&(h.published<=newest+pd.Timedelta(hours=2))]
    counts=d.symbol.str.upper().value_counts()
    rows=[]
    for r in d.itertuples():
        name=str(r.name).strip();symbol=str(r.symbol).upper()
        name_terms=[name] if len(name)>3 and name.lower() not in COMMON_NAMES else []
        names=name_terms+ALIASES.get(r.asset_id,[])
        # Full project names, explicit aliases, or unique non-ambiguous uppercase tickers.
        name_rx=[re.compile(r"(?<!\w)"+re.escape(z)+r"(?!\w)",0 if z.isupper() and len(z)<=5 else re.I) for z in names]
        tick_rx=re.compile(r"(?<!\w)"+re.escape(symbol)+r"(?!\w)") if len(symbol)>=3 and counts.get(symbol)==1 and symbol not in AMBIG_SYMBOLS else None
        for n in h.itertuples():
            title=str(n.headline)
            if any(rx.search(title) for rx in name_rx) or (tick_rx and tick_rx.search(title)):
                topics=[k for k,v in TOPICS.items() if re.search(v,title,re.I)]
                rows.append(dict(asset_id=r.asset_id,source=n.source,published=n.published,headline=title,topic=" | ".join(topics) or "General news",url=n.url))
    return pd.DataFrame(rows,columns=cols).drop_duplicates(["asset_id","url"]).sort_values("published",ascending=False)

def score_snapshot(raw,models,window,min_volume=1e6):
    d=add_sectors(rank_market(raw,min_volume,window))
    probs=predict(d,models,window)
    d=d.join(probs)
    # No missing fundamental substitution. Composite is a transparent research heuristic, not a trained target.
    complete=d.ml_score.notna()&d[["momentum_score","liquidity_score","float_score"]].notna().all(axis=1)
    d["ml_percentile"]=np.nan;d["fundamental_score"]=np.nan;d["research_score"]=np.nan;d["experimental_ai_rank"]=np.nan
    d.loc[complete,"ml_percentile"]=d.loc[complete,"ml_score"].rank(pct=True)*100
    d.loc[complete,"fundamental_score"]=.5*d.loc[complete,"liquidity_score"]+.5*d.loc[complete,"float_score"]
    d.loc[complete,"research_score"]=.5*d.loc[complete,"momentum_score"]+.5*d.loc[complete,"fundamental_score"]
    d.loc[complete,"experimental_ai_rank"]=.5*d.loc[complete,"ml_percentile"]+.2*d.loc[complete,"momentum_score"]+.3*d.loc[complete,"fundamental_score"]
    return d.sort_values(["research_score","rank"],ascending=[False,True],na_position="last")

def attach_evidence(d,results):
    news=match_news(d,results.get("news"),d["asof"].max())
    p=results.get("protocol",pd.DataFrame());chains=results.get("chains",pd.DataFrame())
    d=d.copy()
    d["headline_matches"]=d.asset_id.map(news.groupby("asset_id").size()).fillna(0).astype(int)
    d["protocol_records"]=d.asset_id.map(p.groupby("asset_id").size()).fillna(0).astype(int) if "asset_id" in p else 0
    d["has_chain_tvl"]=d.asset_id.isin(chains.asset_id) if "asset_id" in chains else False
    return d,news,p,chains

def targeted_news(names,asof):
    """Best-effort public Google News RSS search, 30 days, source headlines and links only."""
    from urllib.request import Request,urlopen
    from urllib.parse import urlparse
    from email.utils import parsedate_to_datetime
    import xml.etree.ElementTree as ET
    clean=[re.sub(r'[^\w .-]','',str(n))[:80].strip() for n in names][:5]
    clean=[n for n in clean if n]
    if not clean: return pd.DataFrame(columns=["source","published","headline","url"]),[]
    q="("+" OR ".join('"'+n+'"' for n in clean)+") (cryptocurrency OR blockchain OR crypto) when:30d"
    url="https://news.google.com/rss/search?"+urlencode({"q":q,"hl":"en-IE","gl":"IE","ceid":"IE:en"})
    rows=[]
    try:
        with urlopen(Request(url,headers={"User-Agent":"CryptoResearchPortfolio/3.0","Accept":"application/rss+xml"}),timeout=10) as r:payload=r.read(2_000_001)
        if len(payload)>2_000_000 or b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():raise ValueError("Invalid RSS response")
        root=ET.fromstring(payload)
        for i in root.findall(".//item")[:100]:
            title=" ".join((i.findtext("title") or "").split())[:400]
            link=(i.findtext("link") or "").strip()
            source=i.findtext("source") or "Google News search"
            try:dt=pd.Timestamp(parsedate_to_datetime(i.findtext("pubDate"))).tz_convert("UTC")
            except Exception:continue
            if title and urlparse(link).scheme=="https" and urlparse(link).netloc and pd.Timestamp(asof)-pd.Timedelta(days=30)<=dt<=pd.Timestamp(asof)+pd.Timedelta(hours=2):
                rows.append(dict(source=source,published=dt.isoformat(),headline=title,url=link))
        return pd.DataFrame(rows,columns=["source","published","headline","url"]).drop_duplicates("url"),[]
    except Exception as exc:return pd.DataFrame(columns=["source","published","headline","url"]),[f"30-day headline search unavailable: {type(exc).__name__}"]
