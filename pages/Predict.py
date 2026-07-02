import streamlit as st
import numpy as np
import re, pickle
from pathlib import Path
from collections import Counter

import plotly.graph_objects as go
import matplotlib.pyplot as plt

try:
    from wordcloud import WordCloud
    HAS_WC = True
    WC_ERROR = None
except Exception as e:
    HAS_WC = False
    WC_ERROR = str(e)

try:
    from nltk.corpus import stopwords
    import nltk; nltk.download("stopwords", quiet=True)
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "is","are","was","were","be","been","being","have","has","had","do",
        "does","did","will","would","could","should","may","might","shall",
        "this","that","these","those","i","you","he","she","it","we","they",
        "me","him","her","us","them","my","your","his","its","our","their",
        "what","which","who","when","where","why","how","all","each","from",
        "by","not","so","if","as","up","out","about","into","than","then","said",
    }

# ── Page chrome (matches the rest of the app) ─────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] div { color:#e2e8f0 !important; }
textarea { background: rgba(255,255,255,0.04) !important; color: #e2e8f0 !important; border: 1px solid rgba(255,255,255,0.12) !important; }

/* Fix unreadable text inside st.success / st.info / st.warning / st.error boxes */
[data-testid="stAlert"], [data-testid="stAlertContainer"] { color:#e2e8f0 !important; }
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p,
[data-testid="stAlert"] li, [data-testid="stAlertContainer"] li,
[data-testid="stAlert"] div, [data-testid="stAlertContainer"] div,
[data-testid="stAlertContent"] p { color:#e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='background:linear-gradient(90deg,#60a5fa,#a78bfa);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
    "font-size:2.4rem;font-weight:800'>🔮 Predict</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#cbd5e1;margin-bottom:8px'>Paste a news article below and the LSTM model will classify it as "
    "<strong style='color:#34d399'>Real</strong> or <strong style='color:#f87171'>Fake</strong>, with a confidence score.</p>",
    unsafe_allow_html=True,
)

# ── Honest scope note ──────────────────────────────────────────────────────────
with st.expander("ℹ️ What this model actually does (please read)"):
    st.markdown(
        "This model was trained on a public dataset of **Reuters wire articles** (labelled *real*) and "
        "**flagged misinformation articles** (labelled *fake*). It learned to recognise the **writing style and "
        "structure** typical of each group — wire-service phrasing, datelines like `WASHINGTON (Reuters) -`, "
        "sensational language, etc. — rather than independently verifying facts.\n\n"
        "It works best on **full-length political/news articles** similar in style to what it was trained on. "
        "Short snippets, topics outside politics/world news, or articles in a very different style may get "
        "unreliable predictions. Treat this as a writing-style signal, not a fact-checker."
    )

# ── Load model + tokenizer (cached) ────────────────────────────────────────────
MAXLEN = 200
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

@st.cache_resource(show_spinner="Loading LSTM model…")
def load_assets():
    from tensorflow.keras.models import load_model
    model = load_model(MODELS_DIR / "lstm_model.h5")
    with open(MODELS_DIR / "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer

load_error = None
try:
    model, tokenizer = load_assets()
except Exception as e:
    load_error = str(e)

# ── Input ───────────────────────────────────────────────────────────────────── 
text = st.text_area(
    "Article text",
    placeholder="Paste a news article here (the more text, the more reliable the prediction)…",
    height=220,
    label_visibility="collapsed",
)
col_btn, col_count = st.columns([1, 3])
with col_btn:
    run = st.button("🔮 Predict", type="primary", use_container_width=True)
with col_count:
    n_words = len(text.split())
    if n_words:
        msg = f"{n_words} words"
        if n_words < 40:
            msg += " — short input, prediction may be less reliable"
        st.caption(msg)

if load_error:
    st.error(f"Could not load the model: {load_error}")

elif run:
    if not text.strip():
        st.warning("Please paste some article text first.")
    else:
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        seq = tokenizer.texts_to_sequences([text])
        pad = pad_sequences(seq, maxlen=MAXLEN, padding="post", truncating="post")
        prob_real = float(model.predict(pad, verbose=0)[0][0])
        prob_fake = 1 - prob_real
        is_real = prob_real >= 0.5
        confidence = prob_real if is_real else prob_fake

        # OOV check — how much of the input the model actually "saw"
        raw_tokens = re.sub(r"[^a-zA-Z\s]", " ", text).lower().split()
        known = sum(1 for w in raw_tokens if tokenizer.word_index.get(w, 99999) < tokenizer.num_words)
        coverage = known / max(len(raw_tokens), 1) * 100

        # ── Verdict card ────────────────────────────────────────────────────────
        label = "REAL" if is_real else "FAKE"
        color = "#34d399" if is_real else "#f87171"
        glow  = "52,211,153" if is_real else "248,113,113"
        icon  = "✅" if is_real else "🚫"
        st.markdown(
            f"<div style='background:rgba({glow},0.10);border:1px solid rgba({glow},0.35);"
            f"border-radius:18px;padding:32px;text-align:center;margin:18px 0'>"
            f"<div style='font-size:2.6rem'>{icon}</div>"
            f"<div style='color:{color};font-size:2.2rem;font-weight:800;letter-spacing:1px'>{label}</div>"
            f"<div style='color:#94a3b8;font-size:0.95rem;margin-top:4px'>Confidence: {confidence*100:.1f}%</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if n_words < 40:
            st.warning("⚠️ This input is quite short. The model was trained on full articles, so this prediction should be treated as low-confidence regardless of the score above.")
        if coverage < 50:
            st.warning(f"⚠️ Only about {coverage:.0f}% of the words in this text were recognised by the model's vocabulary — the result may be unreliable.")

        # ── Confidence gauge ────────────────────────────────────────────────────
        st.markdown("### Confidence Gauge")
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=round(prob_real*100, 1),
            number={"suffix": "%", "font": {"size": 30, "color": "#e2e8f0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(248,113,113,0.15)"},
                    {"range": [50, 100], "color": "rgba(52,211,153,0.15)"},
                ],
                "threshold": {"line": {"color": "#e2e8f0", "width": 2}, "thickness": 0.8, "value": 50},
            },
            title={"text": "P(Real)", "font": {"color": "#94a3b8", "size": 13}},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=240, margin=dict(t=40, b=10, l=30, r=30))
        st.plotly_chart(fig_g, use_container_width=True)

        # ── Word cloud + keyword chart ──────────────────────────────────────────
        clean_words = [w for w in raw_tokens if w and w not in STOPWORDS and len(w) > 2]
        freq_c = Counter(clean_words)
        top15 = freq_c.most_common(15)
        top10_set = {w for w, _ in freq_c.most_common(10)}

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ☁️ Word Cloud")
            if HAS_WC and clean_words:
                wc_color = (140, 270) if is_real else (0, 20)
                def nc(*a, **kw):
                    return f"hsl({np.random.randint(*wc_color)},70%,{np.random.randint(55,80)}%)"
                wc = WordCloud(width=660, height=300, background_color=None, mode="RGBA",
                                color_func=nc, max_words=60, collocations=False).generate(" ".join(clean_words))
                fig, ax = plt.subplots(figsize=(6.6, 3)); fig.patch.set_alpha(0); ax.set_facecolor("none")
                ax.imshow(wc, interpolation="bilinear"); ax.axis("off")
                st.pyplot(fig, use_container_width=True)
            else:
                st.info("Install `wordcloud` to enable this visual.")
                if WC_ERROR:
                    st.caption(f"Import error: {WC_ERROR}")

        with c2:
            st.markdown("#### 📈 Top Keywords")
            if top15:
                ws, cs = zip(*top15)
                fig2 = go.Figure(go.Bar(
                    x=list(cs)[::-1], y=list(ws)[::-1], orientation="h",
                    marker_color=color, marker_line_width=0,
                ))
                fig2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#94a3b8", height=320, margin=dict(t=8, b=8, l=8, r=8),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Frequency"),
                )
                st.plotly_chart(fig2, use_container_width=True)

        # ── Highlighted text ─────────────────────────────────────────────────────
        st.markdown("#### 🖊 Highlighted Keywords in Context")
        parts = []
        for tok in text.split():
            ct = re.sub(r"[^a-zA-Z]", "", tok).lower()
            if ct in top10_set:
                parts.append(f'<span style="background:rgba({glow},0.35);border-radius:4px;padding:1px 3px"><strong>{tok}</strong></span>')
            else:
                parts.append(tok)
        st.markdown(
            f'<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);'
            f'border-radius:12px;padding:18px;color:#cbd5e1;font-size:0.9rem;line-height:1.9;'
            f'max-height:260px;overflow-y:auto">{" ".join(parts)}</div>',
            unsafe_allow_html=True,
        )

        st.caption("Want the full five-layer breakdown — linguistic fingerprint, sentence-length distribution and more? Visit the **Explainability** page.")

else:
    st.markdown(
        "<div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);"
        "border-radius:14px;padding:28px;text-align:center;color:#64748b;margin-top:12px'>"
        "Paste an article above and click <strong style='color:#94a3b8'>Predict</strong> to see the verdict, "
        "confidence gauge, and keyword breakdown.</div>",
        unsafe_allow_html=True,
    )
