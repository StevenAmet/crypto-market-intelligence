"""Offline smoke tests with mocked provider responses. Fictional fixtures are never served in app."""
import unittest
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest
from test_live_scan import fixture
import pandas as pd
class TestUI(unittest.TestCase):
    def test_one_click_workflow(self):
        with patch("scan_pipeline_v3.markets",return_value=(fixture(),[])),patch("scan_pipeline_v3.enrich",return_value=({},[])),patch("scan_pipeline_v3.targeted_news",return_value=(pd.DataFrame(),[])):
            at=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=70).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.button[0].label,"Run live AI market scan")
            at.button[0].click().run()
            self.assertFalse(at.exception,[e.value for e in at.exception])
            self.assertFalse(at.error,[e.value for e in at.error])
            self.assertEqual(at.metric[0].value,"200")
            self.assertGreaterEqual(len(at.dataframe),4)
if __name__=="__main__":unittest.main()
