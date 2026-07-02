import streamlit as st

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
[data-testid="stMarkdownContainer"] p { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("<div style='text-align:center;padding:60px 0 20px'><span style='font-size:4rem'>📰</span></div>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align:center;background:linear-gradient(90deg,#a78bfa,#60a5fa,#34d399);-webkit-background-clip:text;-webkit-text-fill-color:transparent;font-size:3rem;font-weight:800'>Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#94a3b8;font-size:1.15rem;margin-bottom:48px'>Deep-learning powered misinformation detection with explainable AI</p>", unsafe_allow_html=True)

# ── Feature cards via columns ─────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
card_style = (
    "background:rgba(255,255,255,0.05);"
    "border:1px solid rgba(255,255,255,0.10);"
    "border-radius:16px;padding:24px 18px;text-align:center;"
)

for col, icon, title, desc in [
    (c1, "🔮", "Real-Time Prediction", "BiLSTM model classifies articles instantly with confidence scoring"),
    (c2, "🧠", "Explainability",        "Word clouds, keyword highlights & confidence gauges show why"),
    (c3, "📊", "Model Dashboard",       "ANN vs LSTM vs BiLSTM performance compared side-by-side"),
    (c4, "📖", "Documentation",         "Design philosophy, framework & user-testing insights"),
]:
    with col:
        st.markdown(
            f"<div style='{card_style}'>"
            f"<div style='font-size:2.2rem;margin-bottom:10px'>{icon}</div>"
            f"<div style='color:#e2e8f0;font-weight:700;font-size:0.95rem;margin-bottom:8px'>{title}</div>"
            f"<div style='color:#64748b;font-size:0.82rem'>{desc}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

# ── Stat pills via columns ────────────────────────────────────────────────────
st.markdown("<div style='margin-top:48px'></div>", unsafe_allow_html=True)
p1, p2, p3 = st.columns(3)
pill_style = (
    "background:rgba(167,139,250,0.12);"
    "border:1px solid rgba(167,139,250,0.25);"
    "border-radius:999px;padding:12px 0;"
    "text-align:center;color:#c4b5fd;font-weight:700;"
)
for col, text in [
    (p1, "🎯  BiLSTM Accuracy: 98%"),
    (p2, "⚡  LSTM Accuracy: 97%"),
    (p3, "🔬  ANN Accuracy: 94%"),
]:
    with col:
        st.markdown(f"<div style='{pill_style}'>{text}</div>", unsafe_allow_html=True)

# ── Nav hint ──────────────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:48px'></div>", unsafe_allow_html=True)
_, mid, _ = st.columns([1, 2, 1])
with mid:
    st.markdown(
        "<div style='background:rgba(96,165,250,0.10);border:1px solid rgba(96,165,250,0.25);"
        "border-radius:12px;padding:14px 28px;text-align:center;color:#93c5fd;font-size:0.95rem'>"
        "👈 Use the sidebar to navigate between pages</div>",
        unsafe_allow_html=True,
    )
