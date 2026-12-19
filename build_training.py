"""Build the bundled derived training panel from local Coin Metrics Community price JSONs.
Each JSON contains one asset's records: asset,time,PriceUSD. Download with Community API:
https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets=btc&metrics=PriceUSD&frequency=1d&start_time=2017-01-01&page_size=10000
Retrieve permitted files within published rate limits; verify provider IDs and no pagination remaining.
Non-commercial CC BY-NC 4.0 data, attributed to Coin Metrics.
"""
import sys,json,base64,gzip
from pathlib import Path
import pandas as pd
from live_model import create_panel
if __name__=="__main__":
    root=Path(sys.argv[1]);rows=[]
    for f in sorted(root.glob("*.json")):
        x=pd.DataFrame(json.loads(f.read_text()))
        if x.empty or x.asset.nunique()!=1 or x.asset.iloc[0]!=f.stem:raise ValueError(f"Bad identity in {f}")
        rows.append(x.rename(columns={"time":"date","PriceUSD":"price"})[["date","asset","price"]])
    history=pd.concat(rows,ignore_index=True)
    panel=create_panel(history)
    dest=Path(__file__).with_name("training_panel.csv.gz.b64")
    dest.write_bytes(base64.b64encode(gzip.compress(panel.to_csv(index=False,float_format="%.8g").encode(),mtime=0)))
    meta={"source":"Coin Metrics Community API PriceUSD — CC BY-NC 4.0","assets":sorted(history.asset.unique()),"price_rows":len(history),"derived_rows":len(panel),"first_price_date":history.date.min(),"last_price_date":history.date.max(),"first_anchor":str(panel.date.min().date()),"last_anchor":str(panel.date.max().date())}
    Path(__file__).with_name("training_provenance.json").write_text(json.dumps(meta,indent=2))
    print(meta,"encoded bytes",dest.stat().st_size)
