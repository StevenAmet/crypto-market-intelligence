import unittest,io,zipfile
import pandas as pd
import numpy as np
from data import demo_market,demo_history,parse_cmc
from screen import rank_market
from model import features,split_data,train_models,FEATURES
from download_history import read_archive

class TestResearch(unittest.TestCase):
    def test_market(self):
        d=rank_market(demo_market())
        self.assertEqual(len(d),200)
        self.assertTrue(d.loc[~d.eligible,"opportunity_score"].isna().all())
        self.assertTrue(d.opportunity_score.dropna().between(0,100).all())
        self.assertTrue((d.loc[d.tags.str.contains("stablecoin"),"eligible"]==False).all())
    def test_api_parse(self):
        item={"id":1,"symbol":"BTC","name":"Bitcoin","cmc_rank":1,"tags":["mineable"],"num_market_pairs":20,
              "last_updated":"2025-12-31T12:00:00Z","quote":[{"symbol":"USD","price":100,"market_cap":10000,"fully_diluted_market_cap":11000,"volume_24h":200,"percent_change_7d":5,"percent_change_30d":8,"percent_change_90d":10}]}
        x=parse_cmc({"data":[item]})
        self.assertEqual(x.iloc[0].asset_id,"1")
        self.assertEqual(x.iloc[0].price,100)
    def test_archive_ms_us(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w") as z:
            z.writestr("a.csv","1704067200000,1,1,1,10\n1735689600000000,2,2,2,11\n")
        d=read_archive(buf.getvalue())
        self.assertEqual(d.date.tolist(),["2024-01-01","2025-01-01"])
    def test_models(self):
        history=demo_history()
        p=features(history,"DEMO-BTC",180)
        a,b,_,cut=split_data(p,180)
        self.assertLess(a.label_end.max(),cut)
        self.assertGreaterEqual(b.date.min(),cut)
        # One feature row matches the same computation using only past prices.
        day=pd.Timestamp("2024-12-31")
        short=history[pd.to_datetime(history.date)<=day]
        pp=features(short,"DEMO-BTC",180)
        x=p[(p.asset_id=="DEMO-001")&(p.date==day)][FEATURES].iloc[0]
        y=pp[(pp.asset_id=="DEMO-001")&(pp.date==day)][FEATURES].iloc[0]
        np.testing.assert_allclose(x.to_numpy(float),y.to_numpy(float))
        stat,cur,meta=train_models(p,180)
        self.assertEqual(len(stat),5)
        self.assertEqual(len(cur),40)
        self.assertTrue(cur["Ensemble score"].between(0,1).all())
        print("Synthetic-only metrics:",stat.round(3).to_dict("records"))
    def test_benchmark(self):
        p=features(demo_history(),"DEMO-BTC",365)
        a,b,_,cut=split_data(p,365)
        self.assertLess(a.label_end.max(),cut)

if __name__=="__main__":unittest.main()
