"""Re-download the fixed historical sample, using today's free catalog permissions.
The source is retrospective and can be revised, so an exact historical-vintage
reproduction is not guaranteed. The committed derived panel is the tested snapshot.
Usage: python collect_multifactor_v5.py /tmp/cm-v5-history
Then: python build_multifactor_v5.py /tmp/cm-v5-history
"""
import argparse,json,time
from pathlib import Path
from collections import defaultdict
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from multifactor_v5 import METRICS
from mobile_history_v4 import CM

def fetch(path,params):
    url=CM+"/"+path+"?"+urlencode(params)
    with urlopen(Request(url,headers={"User-Agent":"CryptoResearchPortfolio/5.0"}),timeout=45) as r:
        return json.load(r)

def collect(out):
    manifest=json.loads(Path(__file__).with_name("multifactor_provenance.json").read_text())
    out.mkdir(parents=True,exist_ok=True)
    data=fetch("catalog/metrics",{"metrics":",".join(METRICS)})
    available={m["metric"]:set(next((f.get("assets",[]) for f in m.get("frequencies",[]) if f["frequency"]=="1d"),[])) for m in data["data"]}
    groups=defaultdict(list)
    for asset in manifest["assets"]:
        if (out/(asset+".json")).exists():continue
        cols=tuple(m for m in METRICS if asset in available.get(m,set()))
        if "PriceUSD" not in cols:print("Missing price coverage:",asset);continue
        groups[cols].append(asset)
    for cols,assets in groups.items():
        for i in range(0,len(assets),2):
            aa=assets[i:i+2]
            try:
                payload=fetch("timeseries/asset-metrics",{"assets":",".join(aa),"metrics":",".join(cols),"frequency":"1d","start_time":manifest["first_day"],"end_time":manifest["last_day"],"page_size":10000})
                rows=payload["data"]
                if payload.get("next_page_url") or any(r["asset"] not in aa for r in rows):raise ValueError("Incomplete or unexpected asset")
                for asset in aa:
                    records=[r for r in rows if r["asset"]==asset]
                    if not records:print("No rows:",asset);continue
                    (out/(asset+".json")).write_text(json.dumps(records))
                    print(asset,len(records),",".join(cols),flush=True)
            except Exception as exc:print("Unavailable",aa,type(exc).__name__,str(exc)[:150],flush=True)
            time.sleep(.8)
    missing=[a for a in manifest["assets"] if not (out/(a+".json")).exists()]
    if missing:raise RuntimeError("Historical coverage incomplete; review before rebuilding: "+", ".join(missing))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);args=p.parse_args();collect(args.output)
