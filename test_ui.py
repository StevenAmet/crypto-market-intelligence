"""Offline smoke tests with mocked provider responses. Fictional fixtures are never served in app."""
import unittest
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest
from test_live_scan import fixture
from multifactor_v5 import load_panel,FULL_COLS
import pandas as pd
import numpy as np
class TestUI(unittest.TestCase):
    def test_one_click_workflow(self):
        dates=pd.date_range("2025-01-01",periods=410,name="date")
        hist=pd.DataFrame({"price":np.linspace(.1,.3,410)},index=dates)
        src={"provider":"Fixture","identity":"test","source_url":"https://example.com"}
        net=pd.DataFrame({"AdrActCnt":np.arange(75)+100,"TxCnt":np.arange(75)+200,"FeeTotUSD":np.arange(75)+10},index=dates[-75:])
        am={"end":str(net.index.max().date()),"metrics":{k:{"mean":float(net[k].mean()),"change":.1,"days":30} for k in net}}
        p=pd.DataFrame([{"asset_id":"1958","protocol":"Fixture","protocol_tvl_usd":1000,"fees_30d_usd":10,"revenue_30d_usd":5,"tvl_change_7d_pct":4,"website":"https://example.com"}])
        c=pd.DataFrame([{"asset_id":"1958","chain_tvl_usd":1000}])
        live=load_panel().dropna(subset=["address_growth","tx_growth"]).query("asset == 'trx'").tail(1)[FULL_COLS].copy()
        live["asset_id"]="1958";live["cm_asset"]="trx";live["feature_date"]=pd.Timestamp("2026-12-18")
        with patch("technical_report_v6.volume_history",return_value=(pd.DataFrame({"volume":np.linspace(100,300,len(dates)),"price":hist.price},index=dates),{"provider":"Fixture"},[])),patch("multifactor_feed_v5.collect_live",return_value=(live,{"anchor":"2026-12-18","notices":[]})),patch("scan_pipeline_v3.markets",return_value=(fixture(),[])),patch("scan_pipeline_v3.enrich",return_value=({"protocol":p,"chains":c},[])),patch("scan_pipeline_v3.targeted_news",return_value=(pd.DataFrame(),[])),patch("mobile_history_v4.history",return_value=(hist,src,[])),patch("mobile_history_v4.network_activity",return_value=(net,am,[])):
            at=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=70).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.button[0].label,"Run live AI market scan")
            at.button[0].click().run()
            self.assertFalse(at.exception,[e.value for e in at.exception])
            self.assertFalse(at.error,[e.value for e in at.error])
            self.assertTrue(any(m.label=="Combined AI coverage" and m.value=="1" for m in at.metric))
            for page in ["Fundamentals","Technicals","Model testing","More research","Market overview"]:
                at.selectbox(key="research_view").set_value(page).run()
                self.assertFalse(at.exception,[e.value for e in at.exception])
                self.assertFalse(at.error,[e.value for e in at.error])
                self.assertGreaterEqual(len(at.metric),1 if page!="More research" else 0)
                if page=="Technicals":
                    self.assertTrue(any("Technical analysis report card" in x.value for x in at.subheader))
                    self.assertTrue(any("Conditional price scenario" in x.value for x in at.subheader))
                    for overlay in ["Moving averages","Support and resistance","Bollinger Bands","Price only"]:
                        next(x for x in at.selectbox if x.label=="Chart overlay").set_value(overlay).run()
                        self.assertFalse(at.exception,[e.value for e in at.exception])
                    for timeframe in ["Weekly","Monthly","Daily"]:
                        next(x for x in at.selectbox if x.label=="Chart timeframe").set_value(timeframe).run()
                        self.assertFalse(at.exception,[e.value for e in at.exception])
                    next(x for x in at.selectbox if x.label=="Scenario type").set_value("Breakout and retest").run()
                    self.assertFalse(at.exception,[e.value for e in at.exception])
                if page=="Model testing":self.assertTrue(any(m.label=="Combined AI AUC" for m in at.metric))
                if page=="Fundamentals":self.assertTrue(any(m.label=="Combined AI score" for m in at.metric))
if __name__=="__main__":unittest.main()
