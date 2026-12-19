import unittest
import numpy as np
import pandas as pd
from multifactor_v5 import METRICS,FULL_COLS,TECH_COLS,CORE,features,load_panel,train_multifactor,score_live,daily_frame
from multifactor_feed_v5 import identity_map

class MultiFactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel=load_panel()
        cls.bundle=train_multifactor(365,cls.panel)
    def test_real_panel_and_purged_matched_test(self):
        d=self.panel;b=self.bundle
        self.assertGreaterEqual(d.asset.nunique(),100)
        self.assertGreaterEqual(d.dropna(subset=CORE).asset.nunique(),40)
        for key in ["adoption_meta","technical_meta"]:
            m=b[key];self.assertLess(m["train_labels_end"],m["test_start"])
        self.assertEqual(len(b["comparison"]),4)
        self.assertEqual(b["comparison"].n.nunique(),1)
        self.assertEqual(b["comparison"].picks.nunique(),1)
        self.assertTrue(b["comparison"].auc.between(0,1).all())
        self.assertTrue(b["comparison"].hit.between(0,1).all())
    def test_features_use_only_observable_past(self):
        ix=pd.date_range("2020-01-01",periods=440,name="date")
        t=np.arange(len(ix))
        d=pd.DataFrame({"PriceUSD":100+t*.5+np.sin(t),"AdrActCnt":100+t,"TxCnt":200+t*2,"CapMrktCurUSD":1e9+t*1e6,"SplyCur":100000+t},index=ix)
        btc=pd.Series(100+t*.3,index=ix)
        anchor=ix[330];x=features(d,btc).loc[anchor]
        change=d.copy();change.loc[anchor:,[c for c in METRICS if c!="PriceUSD"]]*=1000
        change.loc[ix[331]:,"PriceUSD"]*=1000
        b=btc.copy();b.loc[ix[331]:]*=100
        pd.testing.assert_series_equal(x,features(change,b).loc[anchor])
        d.loc[ix[320]:ix[329],"AdrActCnt"]=np.nan
        self.assertTrue(pd.isna(features(d,btc).loc[anchor,"address_growth"]))
    def test_missing_fundamentals_do_not_generate_combined_score(self):
        row=self.panel.dropna(subset=FULL_COLS).iloc[0:1][FULL_COLS].copy()
        actual=score_live(row,self.bundle)
        self.assertTrue(actual.combined_ai.between(0,1).all())
        no_fund=row.copy();no_fund["address_growth"]=np.nan
        scored=score_live(no_fund,self.bundle)
        self.assertTrue(scored.technical_ai.notna().all())
        self.assertTrue(scored.combined_ai.isna().all())
        self.assertEqual(scored.network_signal.iloc[0],"Unavailable")
        missing_tech=row.copy();missing_tech["ma200_gap"]=np.nan
        self.assertTrue(score_live(missing_tech,self.bundle).combined_ai.isna().all())
    def test_exact_identity(self):
        u=pd.DataFrame([{"asset_id":"1","name":"Bitcoin","symbol":"BTC"},{"asset_id":"1958","name":"TRON","symbol":"TRX"},{"asset_id":"fake","name":"Another Tron","symbol":"TRX"}])
        ref=[{"asset":"btc","full_name":"Bitcoin"},{"asset":"trx","full_name":"TRON"}]
        self.assertEqual(identity_map(u,ref,{"btc","trx"}),{"1":"btc","1958":"trx"})
        duplicate=pd.concat([u,pd.DataFrame([{"asset_id":"duplicate","name":"TRON","symbol":"TRX"}])])
        self.assertNotIn("1958",identity_map(duplicate,ref,{"btc","trx"}))
    def test_no_fill_daily_gaps(self):
        d=daily_frame([{"asset":"a","time":"2025-01-01","PriceUSD":"1"},{"asset":"a","time":"2025-01-03","PriceUSD":"2"}])
        self.assertTrue(pd.isna(d.loc["2025-01-02","PriceUSD"]))
        self.assertTrue(d.AdrActCnt.isna().all())
if __name__=="__main__":unittest.main()
