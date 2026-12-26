"""Streamlit entry point for the RF modulation classification project."""

import runpy
from pathlib import Path


runpy.run_path(str(Path(__file__).with_name("app_rf.py")), run_name="__main__")
