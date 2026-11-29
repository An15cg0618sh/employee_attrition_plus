"""Streamlit AppTest verification across all 11 navigation views and workflows."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from app import PAGES


def test_app_renders_all_pages_without_exception() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised an exception: {at.exception}"


def test_rerun_preserves_loaded_models_without_retraining() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
    base_id = at.session_state["baseline_bundle"].model_id
    opt_id = at.session_state["optimized_bundle"].model_id

    # Ordinary rerun should preserve exact same model bundles
    at.run()
    assert not at.exception
    assert at.session_state["baseline_bundle"].model_id == base_id
    assert at.session_state["optimized_bundle"].model_id == opt_id


def test_prediction_and_explainability_ui_workflows() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()

    # Prediction Explorer -> Run Aggregate Batch Prediction
    at.sidebar.radio[0].set_value("Prediction Explorer").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception

    # Explainable AI -> Compute Global Explanation
    at.sidebar.radio[0].set_value("Explainable AI").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert len(at.session_state["global_explanations"]) >= 1
