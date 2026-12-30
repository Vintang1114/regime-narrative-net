"""Streamlit dashboard (Week 4 starter). Run with ``make app``.

It opens the DuckDB file read-only and shows prices, the DMD baseline and recent runs.
"""

from __future__ import annotations

import streamlit as st

from regime_net import db
from regime_net.config import Settings
from regime_net.dmd import baseline_features


def main() -> None:
    settings = Settings.from_env()
    st.set_page_config(page_title="Regime Narrative Net", layout="wide")
    st.title("Market Regime & Narrative Network")

    if not settings.db_path.exists():
        st.info(f"No database at `{settings.db_path}`. Run `make data` first.")
        return

    con = db.connect(settings.db_path, read_only=True)
    try:
        returns = db.load_log_returns(con, settings.universe)
        if returns.empty:
            st.warning("Database has no prices yet. Run `make data`.")
            return

        window = st.sidebar.slider("DMD window (days)", 20, 250, 60, step=5)
        st.subheader("Cumulative log returns")
        st.line_chart(returns.cumsum())

        st.subheader("Rolling DMD diagnostics (pure-math baseline)")
        feats = baseline_features(returns, window)
        st.line_chart(feats[["spectral_radius", "recon_error"]])
        st.line_chart(feats[["density", "avg_clustering"]])

        st.subheader("Recent runs")
        st.dataframe(con.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 20").df())
        st.caption("Narrative sentiment overlay arrives in Week 3/4.")
    finally:
        con.close()


if __name__ == "__main__":
    main()
