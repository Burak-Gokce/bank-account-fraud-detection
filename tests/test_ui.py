import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class Screens(unittest.TestCase):
    def test_switch_modes(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        ui = AppTest.from_file(str(app), default_timeout=60).run()
        self.assertFalse(ui.exception)
        for mode in (2, 1):
            ui.button(key=f"mode_{mode}").click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(ui.session_state["page"], mode)
