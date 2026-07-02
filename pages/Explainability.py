import streamlit as st
import plotly.graph_objects as go
import re, numpy as np
from collections import Counter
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

st.markdown("""
<style>
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] div { color:#e2e8f0 !important; }

/* Fix unreadable text inside st.success / st.info / st.warning / st.error boxes */
[data-testid="stAlert"], [data-testid="stAlertContainer"] { color:#e2e8f0 !important; }
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p,
[data-testid="stAlert"] li, [data-testid="stAlertContainer"] li,
[data-testid="stAlert"] div, [data-testid="stAlertContainer"] div,
[data-testid="stAlertContent"] p { color:#e2e8f0 !important; }

[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
[data-testid="stSidebar"] { background: rgba(15,12,41,0.95) !important; }
[data-testid="stSidebar"] * { color: #e0e0ff !important; }
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<h1 style='background:linear-gradient(90deg,#34d399,#a78bfa);"
    "-webkit-background-clip:text;-webkit-text-fill-color:transparent;"
    "font-size:2.4rem;font-weight:800'>🔍 Explainability Panel</h1>",
    unsafe_allow_html=True,
)
st.markdown("<p style='color:#cbd5e1;margin-bottom:20px'>Understand <em>why</em> the model made its decision — addressing the core research gap in black-box NLP classifiers.</p>", unsafe_allow_html=True)

# ── Research gap callout ──────────────────────────────────────────────────────
st.info(
    "**🎯 Research Gap Addressed**  \n"
    "LSTM/BiLSTM models are opaque — users cannot see *why* an article is flagged.  \n"
    "This panel provides **five interpretability layers** that translate model internals into human-readable signals, building trust and supporting fact-checkers."
)

# ── Five layers ───────────────────────────────────────────────────────────────
st.markdown("### Five Interpretability Layers")
layers = [
    ("📊", "Confidence Gauge",             "Maps the raw sigmoid output (0–1) to a 0–100% dial. The 50% threshold line encodes the decision boundary visually."),
    ("☁️", "Semantic Word Cloud",           "Generated from stopword-filtered tokens. Font size ∝ frequency. Colour-coded by predicted label for instant gestalt."),
    ("📈", "Keyword Frequency Chart",       "Top-15 meaningful terms ranked by count. Repetition patterns common in propaganda become immediately visible."),
    ("🖊", "In-context Keyword Highlighting","Original article re-rendered with top-10 keywords highlighted inline — shows *where* in the article signals appear."),
    ("🔬", "Linguistic Fingerprint",        "Lexical diversity (TTR), exclamation density, and ALL-CAPS ratio — empirically linked to misinformation writing style."),
]
for i, (icon, title, desc) in enumerate(layers, 1):
    with st.expander(f"{icon} Layer {i}: {title}", expanded=(i==1)):
        st.markdown(f"<p style='color:#e2e8f0'>{desc}</p>", unsafe_allow_html=True)

# ── Live demo ─────────────────────────────────────────────────────────────────
st.markdown("### Live Explainability Demo")
st.caption("Paste any article text below to explore all five layers without running a prediction.")

demo = st.text_area("Article text", placeholder="Paste article text here…", height=160, label_visibility="collapsed")
run  = st.button("🔬 Analyse Text", type="primary")

if run and demo.strip():
    raw_words   = demo.split()
    clean_words = [re.sub(r"[^a-zA-Z]","",w).lower() for w in raw_words]
    clean_words = [w for w in clean_words if w and w not in STOPWORDS and len(w)>2]
    freq_c      = Counter(clean_words)
    top15       = freq_c.most_common(15)
    top10_set   = {w for w,_ in freq_c.most_common(10)}

    # Word cloud + bar
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### ☁️ Word Cloud")
        if HAS_WC and clean_words:
            def nc(*a,**kw): return f"hsl({np.random.randint(200,270)},70%,{np.random.randint(55,80)}%)"
            wc = WordCloud(width=660,height=300,background_color=None,mode="RGBA",
                           color_func=nc,max_words=60,collocations=False).generate(" ".join(clean_words))
            fig,ax=plt.subplots(figsize=(6.6,3)); fig.patch.set_alpha(0); ax.set_facecolor("none")
            ax.imshow(wc,interpolation="bilinear"); ax.axis("off")
            st.pyplot(fig, use_container_width=True)
        else:
            st.info("Run `pip install wordcloud` to enable word clouds.")
            if WC_ERROR:
                st.caption(f"Import error: {WC_ERROR}")

    with c2:
        st.markdown("#### 📈 Top Keywords")
        if top15:
            ws,cs = zip(*top15)
            fig2 = go.Figure(go.Bar(
                x=list(cs)[::-1], y=list(ws)[::-1], orientation="h",
                marker_color="rgba(167,139,250,0.8)", marker_line_width=0,
            ))
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8", height=320, margin=dict(t=8,b=8,l=8,r=8),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Frequency"),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # Highlighted text
    st.markdown("#### 🖊 Highlighted Text")
    parts = []
    for tok in raw_words:
        ct = re.sub(r"[^a-zA-Z]","",tok).lower()
        if ct in top10_set:
            parts.append(f'<span style="background:rgba(167,139,250,0.35);border-radius:4px;padding:1px 3px"><strong>{tok}</strong></span>')
        else:
            parts.append(tok)
    st.markdown(
        f'<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);'
        f'border-radius:12px;padding:18px;color:#cbd5e1;font-size:0.9rem;line-height:1.9;'
        f'max-height:260px;overflow-y:auto">{" ".join(parts)}</div>',
        unsafe_allow_html=True,
    )

    # Linguistic fingerprint
    st.markdown("#### 🔬 Linguistic Fingerprint")
    sentences   = [s.strip() for s in re.split(r"[.!?]+", demo) if s.strip()]
    sent_lens   = [len(s.split()) for s in sentences]
    all_ws      = demo.split()
    unique_ws   = set(re.sub(r"[^a-zA-Z]","",w).lower() for w in all_ws)
    ttr         = len(unique_ws) / max(len(all_ws),1) * 100
    excl_count  = demo.count("!")
    caps_words  = [w for w in all_ws if w.isupper() and len(w)>1]
    excl_r      = excl_count / max(len(sentences),1) * 100
    caps_r      = len(caps_words) / max(len(all_ws),1) * 100

    fp1, fp2 = st.columns(2)
    with fp1:
        if sent_lens:
            fig3 = go.Figure(go.Histogram(
                x=sent_lens, nbinsx=15,
                marker_color="rgba(96,165,250,0.7)",
                marker_line_color="rgba(96,165,250,1)", marker_line_width=1,
            ))
            fig3.update_layout(
                title=dict(text="Sentence Length Distribution", font=dict(color="#94a3b8",size=13)),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#94a3b8",
                xaxis=dict(title="Words / sentence", gridcolor="rgba(255,255,255,0.05)"),
                yaxis=dict(title="Count", gridcolor="rgba(255,255,255,0.05)"),
                height=260, margin=dict(t=36,b=8,l=8,r=8),
            )
            st.plotly_chart(fig3, use_container_width=True)

    def gauge_range(value):
        """Scale gauge axis so small-but-nonzero values stay visible, instead of always maxing at 100."""
        if value <= 20:
            return 20
        elif value <= 50:
            return 50
        return 100

    with fp2:
        for label, val, max_range, count_note, color, tip in [
            ("Lexical Diversity (TTR)", ttr, 100, None,
             "#34d399", "Higher = more varied vocab. Fake news often repeats phrases."),
            ("Exclamation Density", excl_r, gauge_range(excl_r),
             f"{excl_count} exclamation mark{'s' if excl_count!=1 else ''} across {len(sentences)} sentence{'s' if len(sentences)!=1 else ''}",
             "#f87171", "High use = emotionally charged / sensational writing."),
            ("ALL-CAPS Word Ratio", caps_r, gauge_range(caps_r),
             f"{len(caps_words)} ALL-CAPS word{'s' if len(caps_words)!=1 else ''} out of {len(all_ws)} total"
             + (f" ({', '.join(caps_words[:5])}{'…' if len(caps_words)>5 else ''})" if caps_words else ""),
             "#fbbf24", "Excessive capitals suggest emotional manipulation."),
        ]:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number", value=round(val,1),
                number={"suffix":"%","font":{"size":22,"color":"#e2e8f0"}},
                gauge={"axis":{"range":[0,max_range]},"bar":{"color":color,"thickness":0.3},
                       "bgcolor":"rgba(0,0,0,0)","borderwidth":0,
                       "steps":[{"range":[0,max_range],"color":"rgba(255,255,255,0.04)"}]},
                title={"text":label,"font":{"color":"#94a3b8","size":11}},
            ))
            fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=140, margin=dict(t=32,b=0,l=24,r=24))
            st.plotly_chart(fig_g, use_container_width=True)
            if count_note:
                st.caption(f"📋 {count_note}")
            st.caption(f"💡 {tip}")

    # Summary
    avg_s   = int(sum(sent_lens)/max(len(sent_lens),1)) if sent_lens else 0
    voc_note = "rich varied vocabulary" if ttr>60 else "repetitive vocabulary — possible misinformation signal"
    st.success(
        f"**Analysis complete.** {len(all_ws)} words · {len(sentences)} sentences · "
        f"avg {avg_s} words/sentence  \n"
        f"Vocabulary: **{voc_note}**  \n"
        f"Exclamation density: **{excl_r:.1f}%** · ALL-CAPS ratio: **{caps_r:.1f}%**"
    )
    if excl_r == 0 and caps_r < 2:
        st.caption(
            "ℹ️ Exclamation density and ALL-CAPS ratio are both low/zero — this just means your text has few or "
            "no `!` characters and few fully-capitalised words (e.g. `BREAKING`), not a measurement error. "
            "Calm, formal writing typically scores near 0% on both."
        )

elif run:
    st.warning("Please paste some text first.")
