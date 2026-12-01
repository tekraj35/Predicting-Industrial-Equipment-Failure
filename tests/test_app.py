"""Tests of the Streamlit dashboard with Streamlit's AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def test_app_starts_without_errors():
    at = run_app()
    assert not at.exception
    assert "Equipment failure risk" in at.title[0].value


def test_default_reading_is_low_risk():
    at = run_app()
    at.button[0].click().run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Risk level"] == "Low" and values["Alarm"] == "No"
    assert at.success


def test_power_failure_reading_raises_alarm():
    at = run_app()
    inputs = {n.label: n for n in at.number_input}
    inputs["Rotational speed [rpm]"].set_value(2800.0)
    inputs["Torque [Nm]"].set_value(8.0)
    at.button[0].click().run()
    values = {m.label: m.value for m in at.metric}
    assert values["Alarm"] == "Yes" and values["Risk level"] == "High"
    assert at.error
    assert "PWF" in at.table[0].value.index.tolist()


def test_no_emoji_in_interface():
    # icons come from the Material icon set, so no emoji characters should appear
    text = open(APP, encoding="utf-8").read()
    assert all(ord(ch) < 0x2190 for ch in text)
