import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from technical_report_v6 import (technical_report,enriched_indicators,scenario,swing_points,
                                fibonacci,parse_market_volume,volume_summary,timeframe_trends,
                                volume_history,clean_prices,timeframe_chart)

class TechnicalReportTests(unittest.TestCase):
    def setUp(self):
        dates=pd.date_range("2024-01-01","2025-03-19",name="date")
        t=np.arange(len(dates))
        self.h=pd.DataFrame({"price":10+.02*t+2*np.sin(t/6)},index=dates)
    def test_indicators_and_timeframes(self):
        r=technical_report(self.h);z=r["history"];v=z.iloc[-1];p=self.h.price
        for n in (50,100,200):self.assertAlmostEqual(v["SMA"+str(n)],p.tail(n).mean())
        self.assertAlmostEqual(v.BBupper,p.tail(20).mean()+2*p.tail(20).std(ddof=0))
        m=p.ewm(span=12,adjust=False,min_periods=12).mean()-p.ewm(span=26,adjust=False,min_periods=26).mean()
        self.assertAlmostEqual(v.MACD,m.iloc[-1]);self.assertAlmostEqual(v.MACDsignal,m.ewm(span=9,adjust=False,min_periods=9).mean().iloc[-1])
        self.assertEqual(r["trends"]["Weekly"]["date"],pd.Timestamp("2025-03-16"))
        self.assertEqual(r["trends"]["Monthly"]["date"],pd.Timestamp("2025-02-28"))
        self.assertEqual(timeframe_chart(p,"Weekly").index[-1],pd.Timestamp("2025-03-16"))
        self.assertEqual(timeframe_chart(p,"Monthly").index[-1],pd.Timestamp("2025-02-28"))
        self.assertEqual(r["alignment"]["available"],7)
        self.assertEqual(sum(r["alignment"][k] for k in ("up","down","neutral")),7)
    def test_no_filling_and_no_future_pivots(self):
        h=self.h.copy();h.iloc[-8]=np.nan
        z=enriched_indicators(h)
        for k in ("SMA50","SMA100","SMA200","MACDhist","BBmid","RSI14"):self.assertTrue(pd.isna(z[k].iloc[-1]),k)
        pivots=swing_points(clean_prices(self.h))
        self.assertTrue(all(x["date"]<=self.h.index[-4] for x in pivots))
        # Values on/after a later date cannot change the prior sliced report.
        past=self.h.iloc[:-20];alter=self.h.copy();alter.iloc[-20:]*=10
        a=technical_report(past);b=technical_report(alter.loc[:past.index[-1]])
        pd.testing.assert_series_equal(a["latest"],b["latest"])
    def test_levels_and_scenarios(self):
        r=technical_report(self.h);last=r["latest"].price
        self.assertTrue(all(x["price"]<last for x in r["levels"]["support"]))
        self.assertTrue(all(x["price"]>last for x in r["levels"]["resistance"]))
        # An explicit observed-level fixture exercises both scenario cases.
        r["levels"]={"support":[{"price":10.0,"source":"observed support"}],"resistance":[{"price":12.0,"source":"observed resistance"},{"price":14.0,"source":"observed resistance"}]}
        for style,expected in [("Pullback and reclaim",12),("Breakout and retest",14)]:
            plan=scenario(r,style)
            self.assertLess(plan["stop"],plan["entry"]);self.assertGreater(plan["target"],plan["entry"]);self.assertEqual(plan["target"],expected)
            self.assertAlmostEqual(plan["rr"],(plan["target"]-plan["entry"])/(plan["entry"]-plan["stop"]))
        r["levels"]["resistance"]=r["levels"]["resistance"][:1]
        self.assertTrue(pd.isna(scenario(r,"Breakout and retest")["target"]))
        r["levels"]["support"]=[];self.assertIn("reason",scenario(r,"Pullback and reclaim"))
    def test_fibonacci_direction_and_insufficient(self):
        ix=pd.date_range("2025-01-01",periods=90)
        p=pd.Series(np.linspace(10,20,90),index=ix)
        f=fibonacci(p);self.assertEqual(f["direction"],"Upswing");self.assertAlmostEqual(dict(f["levels"])[.618],13.82)
        f=fibonacci(p.iloc[::-1].set_axis(ix));self.assertEqual(f["direction"],"Downswing");self.assertAlmostEqual(dict(f["levels"])[.618],16.18)
        self.assertIsNone(fibonacci(p.iloc[:20]))
        p.iloc[-9]=np.nan;self.assertIsNone(fibonacci(p))
    def test_volume_parse_and_coverage(self):
        dates=pd.date_range("2025-01-01",periods=15);stamp=lambda d:int(pd.Timestamp(d,tz="UTC").timestamp()*1000)
        rows=[[stamp(d),100 if i<7 else 200] for i,d in enumerate(dates)]
        rows.append([stamp(dates[-1]+pd.Timedelta(hours=5)),99999])
        payload={"total_volumes":rows,"prices":[[stamp(d),10+i] for i,d in enumerate(dates)]}
        d=parse_market_volume(payload,dates[-1])
        self.assertEqual(len(d),14);self.assertEqual(d.index[-1],dates[-2])
        r=volume_summary(d,dates[-2]);self.assertAlmostEqual(r["change"],1);self.assertGreater(r["price_change"],0)
        d.iloc[-2,d.columns.get_loc("volume")]=np.nan
        self.assertIsNone(volume_summary(d,dates[-2]))
        with patch("technical_report_v6.request_json",side_effect=RuntimeError("rate-limited")):
            d,m,n=volume_history("cg:tron","TRON","TRX")
            self.assertTrue(d.empty);self.assertFalse(m);self.assertTrue(n)
    def test_short_and_flat_data(self):
        r=technical_report(self.h.iloc[:1]);self.assertEqual(r["alignment"]["stance"],"Insufficient data")
        f=self.h.copy();f.price=10
        r=technical_report(f);self.assertIsNone(r["fib"]);self.assertTrue(pd.isna(r["latest"].RSI14));self.assertIn("reason",scenario(r,"Pullback and reclaim"))
if __name__=="__main__":unittest.main()
