import unittest,pandas as pd,numpy as np
from unittest.mock import patch
from data import demo_market
from live_model import train,load_training,live_features
from scan_pipeline_v3 import score_snapshot,attach_evidence,match_news,markets,validate_market
def fixture():
    d=demo_market().copy()
    d.loc[d.asset_id=="DEMO-BTC",["asset_id","name","symbol"]]=["1","Bitcoin","BTC"]
    d.loc[d.asset_id=="DEMO-001",["asset_id","name","symbol"]]=["1958","TRON","TRX"]
    d["asof"]=pd.Timestamp.now(tz="UTC")
    d["source"]="CoinMarketCap"
    return d
class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.models,cls.metrics,cls.meta=train(90,365)
    def test_real_panel_and_holdout(self):
        d=load_training();self.assertGreater(len(d),3000);self.assertGreater(d.asset.nunique(),40)
        self.assertLess(self.meta["train_labels_end"],self.meta["holdout_start"])
        self.assertEqual(len(self.metrics),5)
    def test_screen(self):
        d=score_snapshot(fixture(),self.models,90)
        self.assertGreater(d.research_score.notna().sum(),150)
        self.assertTrue(d.research_score.dropna().between(0,100).all())
        self.assertTrue(d.ml_score.dropna().between(0,1).all())
        self.assertTrue(d.loc[~d.eligible,"research_score"].isna().all())
    def test_news(self):
        d=fixture(); now=d["asof"].max()
        n=pd.DataFrame([{"source":"Fixture","published":str(now-pd.Timedelta(days=1)),"headline":"Tron network announces upgrade","url":"https://example.com/1"},{"source":"Fixture","published":str(now-pd.Timedelta(days=31)),"headline":"TRX fees increase","url":"https://example.com/2"},{"source":"Fixture","published":str(now),"headline":"Electronic electronics example","url":"https://example.com/3"}])
        m=match_news(d,n,now)
        self.assertEqual(m[m.asset_id=="1958"].url.tolist(),["https://example.com/1"])
    def test_no_fake_fallback(self):
        with patch("scan_pipeline_v3.fetch_market",side_effect=RuntimeError("unavailable")),patch("scan_pipeline_v3.gecko_market",side_effect=RuntimeError("unavailable")):
            with self.assertRaises(RuntimeError):markets()
    def test_fallback(self):
        d=fixture();d["source"]="CoinGecko (fallback)";d.loc[d.asset_id=="1","asset_id"]="cg:bitcoin";d["ret_90d"]=np.nan
        with patch("scan_pipeline_v3.fetch_market",side_effect=RuntimeError("unavailable")),patch("scan_pipeline_v3.gecko_market",return_value=d):
            fetched,notices=markets();self.assertEqual(fetched.source.iloc[0],"CoinGecko (fallback)");self.assertTrue(notices)
        models,_,_=train(30,365)
        r=score_snapshot(d,models,30);self.assertGreater(r.ml_score.notna().sum(),150)
if __name__=="__main__":unittest.main()
