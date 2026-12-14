"""Streamlit dashboard entry point (placeholder until Phase 6).

Deployed on Streamlit Community Cloud with ``dashboard/requirements.txt``. It reads only the
pre-computed bundle in ``dashboard/data`` and never imports Spark or the ``src`` package.
"""

from __future__ import annotations

import streamlit as st
from data_access import BundleError, load_manifest

SIMULATION_NOTICE = (
    "Academic project. All traffic values come from the historical UCI Metro Interstate "
    "Traffic Volume dataset (2012-2018). The 'real-time' view replays recorded output of a "
    "simulated stream processed in Google Colab; it is not live traffic."
)
PLANNED_SECTIONS = (
    "Overview",
    "Historical analytics",
    "Prediction",
    "Congestion monitoring",
    "Stream replay monitor",
)

st.set_page_config(page_title="Urban traffic prediction", layout="wide")
st.title("Urban traffic prediction and congestion detection")
st.info(SIMULATION_NOTICE)


@st.cache_data(show_spinner=False)
def _manifest() -> dict | None:
    return load_manifest()


try:
    manifest = _manifest()
except BundleError as exc:
    st.error(f"Dashboard bundle is invalid: {exc}")
    st.stop()

if manifest is None:
    st.warning("No dashboard bundle has been exported yet. It is produced in Phase 6.")
    st.markdown("Planned sections: " + ", ".join(PLANNED_SECTIONS) + ".")
else:
    st.caption(
        f"Bundle generated at {manifest['generated_at']} from commit {manifest['source_commit']}."
    )
