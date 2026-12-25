"""Windows must not pay the application-wide stylesheet repolish."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QMainWindow, QPushButton

from ui.interface_preferences import InterfacePreferenceManager
from ui.theme_palette import THEME_DARK, THEME_LIGHT, darken_stylesheet


_SHEET = "QPushButton { background: #F2F4F7; color: #14202E; }"


class WindowsStylesheetScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_theme_sheet_stays_off_the_windows_application(self):
        window = QMainWindow()
        window.setCentralWidget(QPushButton("打开", window))
        manager = InterfacePreferenceManager(
            self.app,
            base_stylesheet=_SHEET,
            theme=THEME_LIGHT,
        )
        if sys.platform == "win32":
            self.assertEqual(self.app.styleSheet(), "")
            self.assertEqual(window.styleSheet(), _SHEET)
            self.assertTrue(window.property("nfWindowThemeSheet"))
        else:
            self.assertEqual(self.app.styleSheet(), _SHEET)

        dialog = QDialog(window)
        dialog.show()
        self.app.processEvents()
        if sys.platform == "win32":
            self.assertEqual(dialog.styleSheet(), _SHEET)

        manager.apply_theme(THEME_DARK)
        if sys.platform == "win32":
            self.assertEqual(self.app.styleSheet(), "")
            self.assertNotEqual(window.styleSheet(), _SHEET)
            self.assertEqual(window.styleSheet(), dialog.styleSheet())
            self.assertTrue(self.app.property("nfDarkMode"))
        dialog.close()
        window.close()

    def test_dark_preview_ink_becomes_light_text(self):
        converted = darken_stylesheet(
            "QTextEdit{background:#FFFEFC;color:#172033;border:1px solid #E1E7EF;}"
        )
        self.assertIn("background:#1B1F24", converted)
        self.assertIn("color:#E6EDF6", converted)
        self.assertNotIn("color:#1B263C", converted)
        self.assertIn("color:#E6EDF6", darken_stylesheet("color:#14202E;"))


if __name__ == "__main__":
    unittest.main()
