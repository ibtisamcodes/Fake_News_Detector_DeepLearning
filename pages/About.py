import streamlit as st

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
[data-testid="stMarkdownContainer"] p { color: #94a3b8; }

/* Fix unreadable text inside st.success / st.info / st.warning / st.error boxes */
[data-testid="stAlert"], [data-testid="stAlertContainer"] { color:#e2e8f0 !important; }
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p,
[data-testid="stAlert"] li, [data-testid="stAlertContainer"] li,
[data-testid="stAlert"] div, [data-testid="stAlertContainer"] div,
[data-testid="stAlertContent"] p { color:#e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='background:linear-gradient(90deg,#fbbf24,#f87171);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
    "font-size:2.4rem;font-weight:800'>📖 Documentation</h1>",
    unsafe_allow_html=True,
)
st.markdown("<p style='color:#cbd5e1;margin-bottom:28px'>UI/UX philosophy, visualization framework, user-testing plan, and project overview.</p>", unsafe_allow_html=True)

# ── 1. UI/UX Design Philosophy ────────────────────────────────────────────────
st.markdown("## 🎨 UI/UX Design Philosophy")
st.markdown("""
The interface is built around three evidence-based UX principles:
""")
p1, p2, p3, p4 = st.columns(4)
box = "background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.09);border-radius:12px;padding:16px;text-align:center"
for col, icon, title, desc in [
    (p1, "🧭", "Low Cognitive Load",       "Each page has one primary purpose. No page exceeds three visual zones."),
    (p2, "🔍", "Progressive Disclosure",   "Home summarises → Predict gives verdict → Explainability drills deeper."),
    (p3, "🤝", "Trust via Transparency",   "Every prediction includes a confidence score and two evidence layers."),
    (p4, "🎨", "Dark Semantic Palette",    "Green = credible, Red = suspicious — universally understood colour coding."),
]:
    with col:
        st.markdown(f"<div style='{box}'><div style='font-size:2rem;margin-bottom:8px'>{icon}</div><strong style='color:#e2e8f0'>{title}</strong><p style='color:#cbd5e1;font-size:0.8rem;margin-top:8px;margin-bottom:0'>{desc}</p></div>", unsafe_allow_html=True)

st.markdown("### Page-by-Page UX Decisions")
for color, name, note in [
    ("#a78bfa","🏠 Home",          "Hero layout with stat pills orients new users instantly without requiring navigation."),
    ("#60a5fa","📰 Predict",       "Single text-area → one button. Result and all XAI visuals in the same scroll flow."),
    ("#34d399","📊 Dashboard",     "Metric cards first → bar chart → radar → curves. Density increases as user scrolls."),
    ("#f87171","🔍 Explainability","Research gap framed at top. Five XAI layers explained before the demo so users understand what they're seeing."),
]:
    st.markdown(f"<div style='border-left:3px solid {color};padding:12px 18px;margin-bottom:10px;background:rgba(255,255,255,0.03);border-radius:0 10px 10px 0'><strong style='color:#e2e8f0'>{name}</strong><br><span style='color:#cbd5e1;font-size:0.85rem'>{note}</span></div>", unsafe_allow_html=True)

st.divider()

# ── 2. Visualization Framework ────────────────────────────────────────────────
st.markdown("## 📊 Visualization Framework")
st.markdown("All charts use **Plotly** (interactive) and **Matplotlib** (word clouds), with transparent backgrounds to integrate with the dark gradient. The five-layer XAI framework:")

for i, (color, title, detail) in enumerate([
    ("#c4b5fd","Confidence Gauge (Plotly Indicator)","Maps sigmoid output (0–1) to 0–100% dial. Threshold line at 50% encodes the decision boundary. Delta vs baseline shows deviation from random chance."),
    ("#34d399","Semantic Word Cloud (WordCloud + Matplotlib)","Stopword-filtered tokens; font size ∝ frequency; colour-coded green/red by predicted label. Immediate visual gestalt of dominant themes."),
    ("#60a5fa","Keyword Frequency Bar Chart (Plotly horizontal bar)","Top-15 meaningful terms ranked by count. Horizontal orientation maximises label readability. Flags repetition patterns common in propaganda."),
    ("#fbbf24","In-context Keyword Highlighting (HTML spans)","Original article re-rendered with top-10 keywords highlighted inline. Preserves reading context — shows *where* influential terms appear, not just which ones."),
    ("#f87171","Linguistic Fingerprint (Histogram + Gauge trio)","Three signals linked to misinformation: (a) sentence-length distribution; (b) type-token ratio; (c) exclamation/ALL-CAPS density."),
], 1):
    with st.expander(f"Layer {i}: {title}"):
        st.write(detail)

st.markdown("**Dashboard charts:** Grouped bar (metric comparison), Radar (four-axis capability polygon), Line charts (training/validation curves, tabbed).")
st.divider()

# ── 3. User Testing ───────────────────────────────────────────────────────────
st.markdown("## 🧪 User Testing Plan")
t1, t2, t3 = st.tabs(["Round 1 — Navigation", "Round 2 — Explainability", "Round 3 — Dashboard"])

with t1:
    st.markdown("**Participants:** 10 non-technical users (students, journalists)")
    st.markdown("**Task:** Open the app cold and predict whether a given article is real or fake.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Target time-to-prediction", "< 60 s")
        st.metric("SUS score target", "> 75")
    with col_b:
        st.metric("Success criterion", "≥ 80% complete unaided")
    st.info("Findings feed into: navigation labels and home-page copy revision.")

with t2:
    st.markdown("**Participants:** 8 fact-checkers and journalism students")
    st.markdown("**Task:** After prediction, explain in own words why the model flagged the article using only the Explainability panel.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("XAI layers referenced", "≥ 3 / 5")
    with col_b:
        st.metric("Correct signal identification", "≥ 70%")
    st.info("Findings feed into: XAI panel tooltip additions and layer ordering.")

with t3:
    st.markdown("**Participants:** 6 ML students and technical reviewers")
    st.markdown("**Task:** Identify the best-performing model and justify using the Dashboard.")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Correct model identification", "100%")
    with col_b:
        st.metric("Task completion time", "< 90 s")
    st.info("Findings feed into: Dashboard axis labels and chart annotation improvements.")

st.divider()

# ── 4. Team Roles ─────────────────────────────────────────────────────────────
st.markdown("## 👥 Project Team")
r1, r2, r3, r4 = st.columns(4)
card_s = "background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:12px;padding:18px;text-align:center"
for col, icon, role, tasks in [
    (r1,"🎨","Frontend Lead","Streamlit layout · dark theme · interactive charts · XAI panel · docs"),
    (r2,"🧠","ML Engineer","ANN/LSTM/BiLSTM · training · metrics · model export"),
    (r3,"📊","Data Engineer","Collection · cleaning · stopwords · train/test split"),
    (r4,"📝","Research Lead","Research gap · XAI framework · literature · report"),
]:
    with col:
        st.markdown(f"<div style='{card_s}'><div style='font-size:2rem;margin-bottom:8px'>{icon}</div><strong style='color:#e2e8f0'>{role}</strong><p style='color:#cbd5e1;font-size:0.78rem;margin-top:8px;margin-bottom:0'>{tasks}</p></div>", unsafe_allow_html=True)

st.divider()

# ── 5. Tech Stack ─────────────────────────────────────────────────────────────
st.markdown("## ⚙️ Tech Stack")
col_fe, col_ml = st.columns(2)
with col_fe:
    st.markdown("**Frontend**")
    st.markdown("- Streamlit 1.x — multi-page app\n- Plotly — interactive charts\n- Matplotlib — word cloud rendering\n- Custom CSS — dark theme system\n- WordCloud library")
with col_ml:
    st.markdown("**ML Backend**")
    st.markdown("- TensorFlow / Keras — model training\n- BiLSTM — primary classifier (98%)\n- LSTM — secondary model (97%)\n- ANN — baseline (94%)\n- NLTK — text preprocessing")
