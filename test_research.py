import unittest
import pandas as pd
from data import demo_market
from screen import rank_market
from research import add_sectors,cycle_snapshot,sector_summary,unlock_schedule,research_basket,basket_scenario,search_headlines
class Research(unittest.TestCase):
    def setUp(self): self.raw=demo_market(); self.d=add_sectors(rank_market(self.raw))
    def test_sectors(self):
        t=sector_summary(self.d);self.assertGreater(len(t),5)
        self.assertEqual(t.assets.sum(),int((self.d.eligible & (self.d.asset_id!="DEMO-BTC")).sum()))
        self.assertGreaterEqual(cycle_snapshot(self.d)["coverage"],10)
    def test_basket(self):
        b,c=research_basket(self.d,10,2)
        self.assertAlmostEqual(b.weight.sum()+c,1)
        self.assertLessEqual(b.sector.value_counts().max(),2)
        self.assertAlmostEqual(basket_scenario(b,-.3,"NO SECTOR",-.2),-.3*b.weight.sum())
    def test_unlocks(self):
        d=self.raw.copy();d["circulating_supply"]=1000
        e=pd.DataFrame([["DEMO-001","2026-01-15",100,"https://example.com/vesting"]],columns=["asset_id","unlock_date","tokens_unlocked","source_url"])
        o=unlock_schedule(e,d,d["asof"].max(),90)
        self.assertAlmostEqual(o.pct_of_snapshot_circulating.iloc[0],.1)
        with self.assertRaises(ValueError):unlock_schedule(pd.concat([e,e]),d,d["asof"].max(),90)
    def test_search(self):
        d=pd.DataFrame({"headline":["Bitcoin + Ethereum","Example"]})
        self.assertEqual(len(search_headlines(d,"+")),1)
if __name__=="__main__":unittest.main()
