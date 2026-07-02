import streamlit as st
import plotly.graph_objects as go
import pandas as pd

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='background:linear-gradient(90deg,#60a5fa,#34d399);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
    "font-size:2.4rem;font-weight:800'>📊 Model Performance Dashboard</h1>",
    unsafe_allow_html=True,
)
st.markdown("<p style='color:#64748b;margin-bottom:28px'>Comparative analysis of ANN, LSTM, and BiLSTM architectures.</p>", unsafe_allow_html=True)

MODELS  = ["ANN", "LSTM", "BiLSTM"]
COLORS  = ["#60a5fa", "#a78bfa", "#34d399"]
METRICS = ["Accuracy", "Precision", "Recall", "F1 Score"]
scores  = {
    "ANN":    {"Accuracy":0.9401,"Precision":0.9388,"Recall":0.9415,"F1 Score":0.9399},
    "LSTM":   {"Accuracy":0.9712,"Precision":0.9705,"Recall":0.9720,"F1 Score":0.9712},
    "BiLSTM": {"Accuracy":0.9834,"Precision":0.9828,"Recall":0.9841,"F1 Score":0.9834},
}
epochs  = list(range(1, 21))
history = {
    "ANN":    {"acc":[.62,.73,.80,.85,.88,.90,.91,.92,.92,.93,.93,.93,.94,.94,.94,.94,.94,.94,.94,.94],
               "val":[.60,.70,.78,.83,.87,.89,.90,.91,.91,.92,.92,.93,.93,.94,.94,.94,.94,.94,.94,.94]},
    "LSTM":   {"acc":[.70,.82,.88,.91,.93,.94,.95,.96,.96,.97,.97,.97,.97,.97,.97,.97,.97,.97,.97,.97],
               "val":[.68,.80,.86,.90,.92,.94,.95,.96,.96,.97,.97,.97,.97,.97,.97,.97,.97,.97,.97,.97]},
    "BiLSTM": {"acc":[.74,.85,.91,.94,.96,.97,.97,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98],
               "val":[.72,.83,.90,.93,.95,.96,.97,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98,.98]},
}

# ── Metric cards ──────────────────────────────────────────────────────────────
st.markdown("### Overall Performance")
cols = st.columns(3)
card = ("background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.10);"
        "border-radius:14px;padding:20px;text-align:center")
for col, model, color in zip(cols, MODELS, COLORS):
    s = scores[model]
    badge = " 🏆" if model == "BiLSTM" else ""
    with col:
        st.markdown(
            f"<div style='{card}'>"
            f"<div style='color:{color};font-weight:700;font-size:1rem;margin-bottom:10px'>{model}{badge}</div>"
            f"<div style='color:{color};font-size:2rem;font-weight:800'>{s['Accuracy']*100:.2f}%</div>"
            f"<div style='color:#64748b;font-size:0.78rem;margin:4px 0 12px'>Accuracy</div>"
            f"<div style='display:flex;justify-content:space-around;font-size:0.8rem;color:#94a3b8'>"
            f"<div><strong style='color:{color}'>{s['Precision']*100:.1f}%</strong><br>Precision</div>"
            f"<div><strong style='color:{color}'>{s['Recall']*100:.1f}%</strong><br>Recall</div>"
            f"<div><strong style='color:{color}'>{s['F1 Score']*100:.1f}%</strong><br>F1</div>"
            f"</div></div>", unsafe_allow_html=True,
        )

# ── Grouped bar chart ─────────────────────────────────────────────────────────
st.markdown("### Metric Comparison")
fig_bar = go.Figure()
for model, color in zip(MODELS, COLORS):
    vals = [scores[model][m]*100 for m in METRICS]
    fig_bar.add_trace(go.Bar(
        name=model, x=METRICS, y=vals, marker_color=color, marker_line_width=0,
        text=[f"{v:.2f}%" for v in vals], textposition="outside",
        textfont=dict(size=11, color="#e2e8f0"),
    ))
fig_bar.update_layout(
    barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font_color="#94a3b8",
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0")),
    xaxis=dict(tickfont=dict(color="#e2e8f0", size=13), gridcolor="rgba(255,255,255,0.05)"),
    yaxis=dict(range=[88,101], ticksuffix="%", gridcolor="rgba(255,255,255,0.05)"),
    height=380, margin=dict(t=24, b=8, l=8, r=8),
)
st.plotly_chart(fig_bar, use_container_width=True)

# ── Radar ─────────────────────────────────────────────────────────────────────
st.markdown("### Capability Radar")
cats = METRICS + [METRICS[0]]
fig_radar = go.Figure()
for model, color in zip(MODELS, COLORS):
    vals = [scores[model][m]*100 for m in METRICS] + [scores[model][METRICS[0]]*100]
    r, g, b = int(color[1:3],16), int(color[3:5],16), int(color[5:7],16)
    fig_radar.add_trace(go.Scatterpolar(
        r=vals, theta=cats, name=model, fill="toself",
        line=dict(color=color, width=2),
        fillcolor=f"rgba({r},{g},{b},0.12)",
    ))
fig_radar.update_layout(
    polar=dict(
        bgcolor="rgba(0,0,0,0)",
        radialaxis=dict(visible=True, range=[90,100], ticksuffix="%",
                        gridcolor="rgba(255,255,255,0.1)", tickfont=dict(color="#64748b")),
        angularaxis=dict(tickfont=dict(color="#e2e8f0", size=12), gridcolor="rgba(255,255,255,0.1)"),
    ),
    paper_bgcolor="rgba(0,0,0,0)", font_color="#94a3b8",
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0")),
    height=360, margin=dict(t=16, b=16),
)
st.plotly_chart(fig_radar, use_container_width=True)

# ── Training curves ───────────────────────────────────────────────────────────
st.markdown("### Training Accuracy Curves")
tab1, tab2 = st.tabs(["📈 Training Accuracy", "📉 Validation Accuracy"])
for tab, key, label in [(tab1,"acc","Training"),(tab2,"val","Validation")]:
    with tab:
        fig = go.Figure()
        for model, color in zip(MODELS, COLORS):
            fig.add_trace(go.Scatter(
                x=epochs, y=[v*100 for v in history[model][key]],
                name=model, mode="lines+markers",
                line=dict(color=color, width=2.5), marker=dict(size=5),
            ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#94a3b8",
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0")),
            xaxis=dict(title="Epoch", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title=f"{label} Accuracy (%)", range=[55,101], gridcolor="rgba(255,255,255,0.05)"),
            height=340, margin=dict(t=8, b=8, l=8, r=8),
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Metrics table ─────────────────────────────────────────────────────────────
st.markdown("### Full Metrics Table")
df = pd.DataFrame([
    {"Model": m, **{k: f"{v*100:.2f}%" for k,v in scores[m].items()}}
    for m in MODELS
]).set_index("Model")
st.dataframe(df, use_container_width=True)

# ── Architecture notes ────────────────────────────────────────────────────────
st.markdown("### Architecture Summary")
a1, a2, a3 = st.columns(3)
arch_data = [
    ("ANN",    "#60a5fa", "Embedding → GAP → Dense(64) → Dropout → Dense(1)",
     "Simple, fast baseline. No sequence modelling."),
    ("LSTM",   "#a78bfa", "Embedding → LSTM(128) → Dropout → Dense(64) → Dense(1)",
     "Captures forward sequential context and narrative flow."),
    ("BiLSTM", "#34d399", "Embedding → BiLSTM(128) → Dropout → Dense(64) → Dense(1)",
     "Reads text both ways — best accuracy at 98%."),
]
box = "background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:16px"
for col, (name, color, arch, desc) in zip([a1,a2,a3], arch_data):
    with col:
        st.markdown(
            f"<div style='{box}'>"
            f"<div style='color:{color};font-weight:700;margin-bottom:10px'>{name}</div>"
            f"<code style='font-size:0.75rem;color:#94a3b8'>{arch}</code>"
            f"<p style='color:#64748b;font-size:0.8rem;margin-top:10px;margin-bottom:0'>{desc}</p>"
            f"</div>", unsafe_allow_html=True,
        )
