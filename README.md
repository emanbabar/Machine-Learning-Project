---
title: AI Analysis Suite
emoji: ⬡
colorFrom: teal
colorTo: indigo
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
license: mit
---

# ⬡ AI Analysis Suite
### Multi-Domain Machine Learning Platform — Final Year Project

A professional, end-to-end machine learning web application covering three real-world ML tasks:

---

## 🖼 Module 1 — Image Classification
- **Model**: `google/vit-base-patch16-224` (Vision Transformer)
- **Task**: Classify any image into 1 of 1,000 ImageNet categories
- **Output**: Top-5 predictions with confidence scores + interactive bar chart

## 💬 Module 2 — Sentiment Analysis
- **Model**: `distilbert-base-uncased-finetuned-sst-2-english`
- **Task**: Analyse sentiment of multiple sentences at once
- **Output**: Per-sentence label & confidence + sentiment distribution chart

## 🏠 Module 3 — House Price Prediction
- **Model**: Random Forest Regressor (Scikit-learn)
- **Task**: Estimate house price from property features
- **Output**: Predicted price + feature importance visualisation

---

## Tech Stack
| Library | Purpose |
|---|---|
| `gradio` | Interactive web UI |
| `transformers` | Pre-trained ViT & DistilBERT models |
| `torch` | PyTorch inference backend |
| `scikit-learn` | Random Forest regression |
| `plotly` | Interactive charts |
| `pandas` | Data handling |

---

## How to Run Locally

```bash
git clone https://huggingface.co/spaces/<your-username>/ai-analysis-suite
cd ai-analysis-suite
pip install -r requirements.txt
python app.py
```

---

## Project Structure
```
├── app.py             # Main Gradio application
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

*Final Year Machine Learning Project — Built with ❤️ using HuggingFace & Gradio*
"# Machine-Learning-Project" 
"#Machine-Learning-Project"
