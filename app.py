import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
import torch
from transformers import (
    pipeline,
    ViTForImageClassification,
    ViTImageProcessor,
)
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. IMAGE CLASSIFICATION  (ViT – ImageNet 1k)
# ─────────────────────────────────────────────
print("Loading image classification model…")
img_processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
img_model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")
img_model.eval()

def classify_image(image: Image.Image):
    if image is None:
        return {}, None
    inputs = img_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = img_model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    top5_idx = probs.topk(5).indices.tolist()
    top5_scores = probs.topk(5).values.tolist()
    labels = [img_model.config.id2label[i].replace("_", " ").title() for i in top5_idx]
    conf_dict = {labels[i]: round(top5_scores[i], 4) for i in range(5)}

    # Plotly bar chart
    fig = go.Figure(go.Bar(
        x=top5_scores[::-1],
        y=labels[::-1],
        orientation="h",
        marker=dict(
            color=top5_scores[::-1],
            colorscale="Teal",
            line=dict(color="rgba(255,255,255,0.2)", width=1)
        ),
        text=[f"{s*100:.1f}%" for s in top5_scores[::-1]],
        textposition="outside",
    ))
    fig.update_layout(
        title="Top-5 Predictions",
        xaxis_title="Confidence",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        margin=dict(l=10, r=40, t=40, b=10),
        height=280,
    )
    return conf_dict, fig


# ─────────────────────────────────────────────
# 2. SENTIMENT ANALYSIS  (DistilBERT SST-2)
# ─────────────────────────────────────────────
print("Loading sentiment model…")
sentiment_pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
)

def analyze_sentiment(texts: str):
    if not texts.strip():
        return "Please enter some text.", None

    sentences = [s.strip() for s in texts.split("\n") if s.strip()]
    if not sentences:
        return "No valid sentences found.", None

    results = sentiment_pipe(sentences)
    rows = []
    for sent, res in zip(sentences, results):
        rows.append({
            "Sentence": sent[:80] + ("…" if len(sent) > 80 else ""),
            "Sentiment": res["label"],
            "Confidence": f"{res['score']*100:.1f}%",
        })
    df = pd.DataFrame(rows)

    pos = sum(1 for r in results if r["label"] == "POSITIVE")
    neg = len(results) - pos

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Positive", x=["Positive"], y=[pos],
        marker_color="#2dd4bf", text=[pos], textposition="outside"
    ))
    fig.add_trace(go.Bar(
        name="Negative", x=["Negative"], y=[neg],
        marker_color="#f87171", text=[neg], textposition="outside"
    ))
    fig.update_layout(
        title="Sentiment Distribution",
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        showlegend=False,
        height=280,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return df, fig


# ─────────────────────────────────────────────
# 3. HOUSE PRICE PREDICTION  (Sklearn RF)
# ─────────────────────────────────────────────
# Synthetic but realistic training data
np.random.seed(42)
N = 500
area      = np.random.randint(500, 5000, N)
bedrooms  = np.random.randint(1, 6, N)
bathrooms = np.random.randint(1, 4, N)
age       = np.random.randint(0, 50, N)
garage    = np.random.randint(0, 3, N)
price = (
    area * 120
    + bedrooms * 15000
    + bathrooms * 10000
    - age * 1500
    + garage * 20000
    + np.random.normal(0, 25000, N)
).clip(50000)

X_train = np.column_stack([area, bedrooms, bathrooms, age, garage])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_scaled, price)

def predict_price(area_val, bed_val, bath_val, age_val, garage_val):
    X = np.array([[area_val, bed_val, bath_val, age_val, garage_val]])
    X_s = scaler.transform(X)
    pred = rf_model.predict(X_s)[0]

    # Feature importance chart
    features = ["Area (sqft)", "Bedrooms", "Bathrooms", "Age (yrs)", "Garage"]
    importance = rf_model.feature_importances_
    fig = px.bar(
        x=importance, y=features, orientation="h",
        color=importance, color_continuous_scale="Teal",
        title="Feature Importance",
        labels={"x": "Importance", "y": ""},
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        coloraxis_showscale=False,
        height=280,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return f"${pred:,.0f}", fig


# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

:root {
    --bg-deep:   #0a0f1e;
    --bg-card:   #111827;
    --bg-hover:  #1a2235;
    --accent:    #2dd4bf;
    --accent2:   #818cf8;
    --text-main: #f0f4ff;
    --text-muted:#94a3b8;
    --border:    rgba(45,212,191,0.18);
    --radius:    14px;
}

body, .gradio-container {
    background: var(--bg-deep) !important;
    font-family: 'Syne', sans-serif !important;
    color: var(--text-main) !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, #0a0f1e 0%, #111827 100%);
    border-bottom: 1px solid var(--border);
    margin-bottom: 1.5rem;
}
.app-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #2dd4bf, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
    letter-spacing: -1px;
}
.app-header p {
    color: var(--text-muted);
    font-size: 1rem;
    font-family: 'Space Mono', monospace;
    margin: 0;
}

/* Tabs */
.tab-nav button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.85rem !important;
    color: var(--text-muted) !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 0.6rem 1.2rem !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
.tab-nav button:hover { color: var(--text-main) !important; }

/* Panels / blocks */
.gr-block, .gr-box, .gradio-block, div[class*="block"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* Buttons */
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    border: none !important;
    border-radius: 8px !important;
    color: #0a0f1e !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    transition: opacity 0.2s !important;
}
button.primary:hover { opacity: 0.88 !important; }

/* Inputs */
input, textarea, select {
    background: #0d1526 !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
    font-family: 'Space Mono', monospace !important;
}
input:focus, textarea:focus { border-color: var(--accent) !important; outline: none !important; }

/* Labels */
label span, .gr-input-label {
    color: var(--text-muted) !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}

/* Sliders */
input[type=range]::-webkit-slider-thumb { background: var(--accent) !important; }
input[type=range]::-webkit-slider-runnable-track { background: var(--border) !important; }

/* Dataframe */
.gr-dataframe table { background: var(--bg-card) !important; }
.gr-dataframe th { background: var(--bg-hover) !important; color: var(--accent) !important; }
.gr-dataframe td { color: var(--text-main) !important; border-color: var(--border) !important; }

/* Prediction output */
.price-output textarea {
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: var(--accent) !important;
    text-align: center !important;
}

/* Section labels */
.section-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: var(--accent);
    margin-bottom: 0.5rem;
}

/* Footer */
.app-footer {
    text-align: center;
    padding: 1.2rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    border-top: 1px solid var(--border);
    margin-top: 2rem;
}
"""

HEADER = """
<div class="app-header">
  <h1>⬡ AI Analysis Suite</h1>

</div>
"""

FOOTER = """
<div class="app-footer">
  Built with Gradio · PyTorch · HuggingFace Transformers · Scikit-learn &nbsp;|&nbsp; Final Year ML Project
</div>
"""

# ─────────────────────────────────────────────
# BUILD INTERFACE
# ─────────────────────────────────────────────
with gr.Blocks(css=CSS, title="AI Analysis Suite", theme=gr.themes.Base()) as demo:

    gr.HTML(HEADER)

    with gr.Tabs(elem_classes="tab-nav"):

        # ── TAB 1: IMAGE CLASSIFICATION ──────────────
        with gr.TabItem("🖼  Image Classification"):
            gr.Markdown("""
### Vision Transformer (ViT-Base-Patch16-224)
Pre-trained on **ImageNet-1k** (1,000 classes). Upload any photo to classify it instantly.
""")
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(type="pil", label="Upload Image", height=300)
                    img_btn   = gr.Button("Classify →", variant="primary")
                with gr.Column(scale=1):
                    img_label = gr.Label(num_top_classes=5, label="Top-5 Predictions")
                    img_chart = gr.Plot(label="Confidence Chart")

            img_btn.click(classify_image, inputs=img_input, outputs=[img_label, img_chart])

        # ── TAB 2: SENTIMENT ANALYSIS ─────────────────
        with gr.TabItem("💬  Sentiment Analysis"):
            gr.Markdown("""
### DistilBERT – Fine-tuned on SST-2
Analyse sentiment of one or more sentences. **Enter each sentence on a new line.**
""")
            with gr.Row():
                with gr.Column(scale=1):
                    sent_input = gr.Textbox(
                        lines=6,
                        label="Input Text (one sentence per line)",
                        placeholder="The product is absolutely fantastic!\nI was really disappointed with the service.\nThe experience was okay, nothing special.",
                    )
                    sent_btn = gr.Button("Analyse →", variant="primary")
                with gr.Column(scale=1):
                    sent_table = gr.Dataframe(label="Results", wrap=True)
                    sent_chart = gr.Plot(label="Distribution")

            sent_btn.click(analyze_sentiment, inputs=sent_input, outputs=[sent_table, sent_chart])

        # ── TAB 3: HOUSE PRICE PREDICTION ─────────────
        with gr.TabItem("🏠  Price Prediction"):
            gr.Markdown("""
### Random Forest Regressor – House Price Estimator
Adjust the property features below and get an instant price estimate with feature importance analysis.
""")
            with gr.Row():
                with gr.Column(scale=1):
                    area_sl  = gr.Slider(500,  5000, value=1800, step=50,  label="Floor Area (sq ft)")
                    bed_sl   = gr.Slider(1,    6,    value=3,    step=1,   label="Bedrooms")
                    bath_sl  = gr.Slider(1,    4,    value=2,    step=1,   label="Bathrooms")
                    age_sl   = gr.Slider(0,    50,   value=10,   step=1,   label="Property Age (years)")
                    gar_sl   = gr.Slider(0,    3,    value=1,    step=1,   label="Garage Spaces")
                    pred_btn = gr.Button("Estimate Price →", variant="primary")
                with gr.Column(scale=1):
                    price_out = gr.Textbox(label="Estimated Price", elem_classes="price-output")
                    feat_chart = gr.Plot(label="Feature Importance")

            pred_btn.click(
                predict_price,
                inputs=[area_sl, bed_sl, bath_sl, age_sl, gar_sl],
                outputs=[price_out, feat_chart],
            )

        # ── TAB 4: ABOUT ──────────────────────────────
        with gr.TabItem("📋  About"):
            gr.Markdown("""
## About This Project

This **Multi-Domain AI Analysis Suite** demonstrates applied machine learning across three real-world use cases:

| Module | Model | Task |
|---|---|---|
| 🖼 Image Classification | ViT-Base-Patch16-224 | ImageNet-1k (1000 classes) |
| 💬 Sentiment Analysis | DistilBERT-SST-2 | Binary sentiment (Positive/Negative) |
| 🏠 House Price Prediction | Random Forest Regressor | Regression on tabular features |

### Technologies Used
- **PyTorch** – Deep learning framework
- **HuggingFace Transformers** – Pre-trained vision & NLP models
- **Scikit-learn** – Classical ML (Random Forest, StandardScaler)
- **Gradio** – Interactive web UI
- **Plotly** – Interactive visualisations

### Methodology
Each module follows a standard ML pipeline:
1. Data collection / pre-processing
2. Model selection & training (or fine-tuned inference)
3. Evaluation & visualisation
4. Deployment via Gradio + HuggingFace Spaces

---
*Final Semester Machine Learning Project*
""")

    gr.HTML(FOOTER)

demo.launch()
