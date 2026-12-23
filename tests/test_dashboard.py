import pytest
from pathlib import Path


def test_dashboard_app_starts_with_streamlit_apptest():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).parents[1] / "dashboard.py")
    app.run(timeout=30)
    assert not app.exception
