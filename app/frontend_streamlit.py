"""Owner: Garis — Frontend Streamlit MVP untuk audit stockout & rekomendasi order.

Blueprint v4.3 Bagian 9:
- Audit permintaan hilang (wajib berlabel estimasi).
- Slider risiko (P15 / P50 / P85 / Newsvendor).
- Simulasi What-If (catatan: mencerminkan prediksi model, bukan efek kausal).
- Ekspor Purchase Order (PO) berbasis MOQ/pack-size.
"""

import streamlit as st

st.set_page_config(page_title="Gasken-ML Demand Planner", layout="wide")
st.title("Censoring-Aware Inventory & Demand Planner (MVP)")
st.info("Kerangka awal Streamlit siap dikembangkan oleh Garis di branch `feat/garis-eval-web`.")
