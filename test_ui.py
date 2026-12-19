"""Offline smoke checks using fictional demo data only."""
import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest
class TestUI(unittest.TestCase):
    def test_workflows(self):
        at=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=70).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.metric[0].value,"200")
        for page in ["Asset research","Market cycles & sectors","Catalysts & news","Portfolio scenarios","Data & methodology","ML model lab"]:
            at.radio[0].set_value(page).run()
            self.assertFalse(at.exception,page)
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error,[x.value for x in at.error])
        self.assertGreaterEqual(len(at.dataframe),2)
        print("All seven Streamlit sections and synthetic ML evaluation passed.")
if __name__=="__main__":unittest.main()
