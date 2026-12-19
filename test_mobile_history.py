import unittest,pandas as pd,numpy as np
from unittest.mock import patch
from mobile_history_v4 import indicators,cg_identity,network_activity,cm_identity
class HistoryTest(unittest.TestCase):
    def test_identification(self):
        catalog=[{"id":"tron","name":"TRON","symbol":"trx"}]
        self.assertEqual(cg_identity("1958","TRON","TRX",catalog)[0],"tron")
        self.assertIsNone(cg_identity("1958","TRON","TRX",catalog*2)[0])
        with patch("mobile_history_v4.request_json",return_value={"data":[{"asset":"trx","full_name":"TRON"}]}):
            self.assertEqual(cm_identity("TRON","TRX"),"trx");self.assertIsNone(cm_identity("Different","TRX"))
    def test_indicators(self):
        idx=pd.date_range("2025-01-01",periods=220,name="date")
        h=pd.DataFrame({"price":np.arange(220)+1.0},index=idx)
        z=indicators(h)
        self.assertEqual(z.RSI14.iloc[-1],100)
        self.assertAlmostEqual(z.SMA50.iloc[-1],np.mean(np.arange(171,221)))
        self.assertEqual(z.drawdown90.iloc[-1],0)
        h.iloc[-3]=np.nan
        self.assertTrue(pd.isna(indicators(h).SMA50.iloc[-1]))
    def test_activity_coverage(self):
        dates=pd.date_range(pd.Timestamp.now(tz="UTC").tz_convert(None).normalize()-pd.Timedelta(days=60),periods=60,name="date")
        d=pd.DataFrame({"AdrActCnt":[100]*30+[200]*30,"TxCnt":np.nan,"FeeTotUSD":np.nan},index=dates)
        with patch("mobile_history_v4.cm_identity",return_value="trx"),patch("mobile_history_v4.cm_series",return_value=d):
            _,m,_=network_activity("TRON","TRX")
            self.assertAlmostEqual(m["metrics"]["AdrActCnt"]["change"],1)
            self.assertTrue(pd.isna(m["metrics"]["TxCnt"]["mean"]))
if __name__=="__main__":unittest.main()
