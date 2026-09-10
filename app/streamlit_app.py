"""Streamlit dashboard entry point.

UI and model wiring will be implemented in a later phase.
"""

import streamlit as st


def main() -> None:
    st.set_page_config(
        page_title="Sensor Anomaly Detection",
        layout="wide",
    )
    st.title("Multivariate Sensor Anomaly Detection")
    st.info(
        "Dashboard scaffold only. Models, data views, and failure warnings "
        "will be added in later project phases."
    )


if __name__ == "__main__":
    main()
