"""Optional free historical data builder using monthly Binance spot archives.
Only use verified ID-to-pair mappings supplied by the researcher. Not automatic symbol matching.
"""
from pathlib import Path
import argparse, io, re, time, zipfile
from urllib.request import urlopen,Request
from urllib.error import HTTPError
import pandas as pd

def read_archive(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.endswith(".csv")]
        if len(names)!=1: raise ValueError("Unexpected archive format")
        with z.open(names[0]) as f: d=pd.read_csv(f,header=None,usecols=[0,4])
    d.columns=["time","close"]
    ts=pd.to_numeric(d.time,errors="coerce")
    # Spot archive timestamps changed from milliseconds to microseconds in Jan 2025.
    dates=pd.Series(pd.NaT,index=d.index,dtype="datetime64[ns, UTC]")
    for mask,unit in [(ts>=1e14,"us"),(ts<1e14,"ms")]:
        dates.loc[mask]=pd.to_datetime(ts.loc[mask],unit=unit,utc=True,errors="coerce")
    d["date"]=dates.dt.strftime("%Y-%m-%d")
    d["close"]=pd.to_numeric(d.close,errors="coerce")
    return d[["date","close"]].dropna()

def fetch(mapping,start,end,cache):
    required={"asset_id","pair","identity_source"}
    if not required.issubset(mapping): raise ValueError("Mapping requires asset_id,pair,identity_source")
    if len(mapping)>50 or mapping.asset_id.duplicated().any() or mapping.pair.duplicated().any():
        raise ValueError("Provide up to 50 distinct verified asset IDs and pairs per batch.")
    months=pd.period_range(start,end,freq="M")
    if not 1<=len(months)<=96 or months[-1]>=pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M"):
        raise ValueError("Request up to 96 completed months only.")
    cache.mkdir(parents=True,exist_ok=True)
    records=[]
    for r in mapping.itertuples():
        pair=str(r.pair).upper().strip()
        if not re.fullmatch(r"[A-Z0-9]{2,20}USDT",pair) or not str(r.identity_source).strip() or pd.isna(r.identity_source):
            raise ValueError("Verify token identity and USDT spot pair, with a source.")
        for m in months:
            fname=f"{pair}-1d-{m}.zip"; p=cache/fname
            if not p.exists():
                url=f"https://data.binance.vision/data/spot/monthly/klines/{pair}/1d/{fname}"
                try:
                    with urlopen(Request(url,headers={"User-Agent":"CryptoResearchPortfolio/1.0"}),timeout=20) as res: raw=res.read()
                    read_archive(raw);p.write_bytes(raw)
                    time.sleep(.25)
                except HTTPError as exc:
                    if exc.code==404:
                        print("Archive not available:",fname)
                        time.sleep(.25)
                        continue
                    raise
            d=read_archive(p.read_bytes()); d=d[d.date.str.startswith(str(m))]
            d["asset_id"]=str(r.asset_id);records.append(d)
    if not records: raise ValueError("No archives downloaded.")
    return pd.concat(records,ignore_index=True)[["date","asset_id","close"]].sort_values(["asset_id","date"])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mapping",required=True);parser.add_argument("--start",required=True);parser.add_argument("--end",required=True)
    parser.add_argument("--output",default="history.csv")
    args=parser.parse_args()
    d=fetch(pd.read_csv(args.mapping,dtype=str),args.start,args.end,Path("archive_cache"))
    d.to_csv(args.output,index=False)
    print(f"Saved {len(d)} daily observations. Check coverage, identity and missing/delisted assets.")
if __name__=="__main__": main()
