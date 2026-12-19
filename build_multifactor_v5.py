"""Build bundled reproducible research features from downloaded Coin Metrics daily records.
Public Community API metrics and date range are listed in provenance; no raw data in app.
The source is retrospective data (not release vintages), CC BY-NC 4.0, non-commercial.
Usage: python build_multifactor_v5.py /path/to/asset_jsons
Each filename is the exact Coin Metrics asset code; content is a list of API records.
"""
import base64,gzip,json,sys
from pathlib import Path
import pandas as pd
from multifactor_v5 import daily_frame,build_panel,METRICS,CORE,FULL_COLS
def build(root):
    frames={}
    for file in sorted(Path(root).glob("*.json")):
        rows=json.loads(file.read_text())
        if not rows or any(r["asset"]!=file.stem for r in rows):raise ValueError(f"Unverified identity in {file}")
        frames[file.stem]=daily_frame(rows)
    panel=build_panel(frames)
    payload=base64.b64encode(gzip.compress(panel.to_csv(index=False,float_format="%.8g").encode(),mtime=0))
    dest=Path(__file__).parent
    files=[]
    for i in range(0,len(payload),300000):
        name=f"multifactor_panel_{i//300000:02d}.b64"
        (dest/name).write_bytes(payload[i:i+300000]);files.append(name)
    adoption=panel.dropna(subset=CORE)
    meta={"source":"Coin Metrics Community API, CC BY-NC 4.0","endpoint":"https://community-api.coinmetrics.io/v4/timeseries/asset-metrics","metrics":METRICS,"assets":sorted(frames),"technical_assets":int(panel.asset.nunique()),"adoption_assets":int(adoption.asset.nunique()),"daily_rows":sum(len(d) for d in frames.values()),"panel_rows":len(panel),"adoption_rows":len(adoption),"first_day":str(min(d.index.min() for d in frames.values()).date()),"last_day":str(max(d.index.max() for d in frames.values()).date()),"first_anchor":str(panel.date.min().date()),"last_anchor":str(panel.date.max().date()),"feature_coverage":{c:int(panel[c].notna().sum()) for c in FULL_COLS},"files":files,"asset_coverage":{a:{m:int(d[m].notna().sum()) for m in METRICS} for a,d in frames.items()}}
    (dest/"multifactor_provenance.json").write_text(json.dumps(meta,indent=2))
    print({k:v for k,v in meta.items() if k not in ["asset_coverage","feature_coverage"]}, "encoded bytes",len(payload))
if __name__=="__main__":build(sys.argv[1])
