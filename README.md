# 📰 Fake News Detection System — v2

A deep-learning powered fake-news classifier with a full explainable-AI frontend
built in Streamlit.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# If wordcloud fails to install on Windows, make sure you're using the
# prebuilt binary wheel (this is the default — don't add --no-binary,
# that forces a from-source build which needs a C compiler):
pip install --upgrade --force-reinstall wordcloud

# 2. Run the app (from the project root folder)
streamlit run app.py
```

## Pages

| Page | URL | Purpose |
|------|-----|---------|
| Home | `/` | Hero landing, model stats, navigation guide |
| Predict | `/Predict` | Paste article → BiLSTM prediction + XAI visuals |
| Dashboard | `/Dashboard` | ANN vs LSTM vs BiLSTM metric comparison |
| Explainability | `/Explainability` | Five-layer XAI research-gap panel |
| Documentation | `/About` | Design philosophy, viz framework, user testing |

## Features Implemented (Frontend Phase)

### ✅ Streamlit UI Design
- Dark gradient theme with semantic colour coding (green = real, red = fake)
- Responsive multi-column layouts
- Consistent typography, section headers, and card system

### ✅ Explainability Interface (Research Gap)
1. **Confidence Gauge** — Plotly Indicator dial (0–100%)
2. **Word Cloud** — colour-coded by prediction label
3. **Keyword Frequency Chart** — horizontal Plotly bar chart
4. **In-context Highlighting** — top-10 keywords highlighted inline
5. **Linguistic Fingerprint** — TTR, exclamation density, ALL-CAPS ratio

### ✅ Dashboard Analytics
- Grouped bar chart (Accuracy / Precision / Recall / F1)
- Radar chart (four-metric polygon per model)
- Training & validation accuracy curves (tabbed)
- Architecture summary cards
- Full metrics table

### ✅ Documentation (About page)
- UI/UX design philosophy (4 principles + page-by-page decisions)
- Visualization framework (5 layers explained)
- User testing plan (3 rounds, n sizes, metrics, success criteria)
- Team roles
- Tech stack

## Project Structure

```
Fake_News_Detector_v2/
├── app.py                  # Home page (entry point)
├── requirements.txt
├── README.md
├── models/
│   ├── bilstm_model.h5     # Primary classifier (98% accuracy)
│   ├── lstm_model.h5       # Secondary model  (97% accuracy)
│   └── tokenizer.pkl       # Keras tokenizer
└── pages/
    ├── Predict.py          # Prediction + XAI visuals
    ├── Dashboard.py        # Model comparison dashboard
    ├── Explainability.py   # Research gap / XAI panel
    └── About.py            # Documentation
```

## Notes
- Run `streamlit run app.py` from the **project root** so model paths resolve correctly
- `wordcloud` must be installed — the Predict page degrades gracefully if it's missing
- NLTK stopwords are downloaded automatically on first run
