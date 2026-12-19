"""Run manually, or schedule on your own computer once daily. No paid endpoints."""
from pathlib import Path
from datetime import datetime,timezone
from data import fetch_market
if __name__=="__main__":
    d=fetch_market()
    folder=Path("market_snapshots")
    folder.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path=folder/f"cmc_{stamp}.csv"
    d.to_csv(path,index=False)
    print(f"Saved {len(d)} current records in {path}. Keep snapshots for point-in-time research.")
