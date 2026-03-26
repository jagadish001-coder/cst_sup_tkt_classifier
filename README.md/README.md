# SupportSort — Customer Support Ticket Classifier

> An end-to-end NLP pipeline that automatically classifies customer support tickets into categories, comparing classical ML approaches to find the best-performing model for short-text classification.

---

## Project Overview

Customer support teams receive hundreds of tickets daily across billing, technical, account, and general topics. Manual triage is slow and error-prone. SupportSort automates this using a progression of NLP models — from a simple keyword baseline up to a fine-tuned LinearSVC — and deploys them in a live Streamlit dashboard.

---

## Models Compared

| Model | Approach | Notes |
|---|---|---|
| Keyword Baseline | Rule-based matching | Establishes a lower bound |
| TF-IDF + Logistic Regression | Classical ML | Fast, interpretable |
| TF-IDF + LinearSVC | Classical ML | Best performance |

**Key finding:** LinearSVC on TF-IDF features achieved the highest macro F1 score, confirming that margin-based classifiers generalise well on high-dimensional sparse text representations — without needing deep learning.

---

## Results

| Model | Macro F1 |
|---|---|
| Keyword Baseline | ~0.52 |
| TF-IDF + Logistic Regression | ~0.78 |
| TF-IDF + LinearSVC | ~0.84 |

---

## Project Structure

```
supportsort/
│
├── data/
│   └── README.md               # Dataset info (20 Newsgroups via sklearn)
│
├── notebooks/
│   └── exploration.ipynb       # EDA and model experiments
│
├── src/
│   ├── preprocess.py           # Text cleaning, tokenisation, TF-IDF vectorisation
│   ├── models.py               # Keyword baseline, Logistic Regression, LinearSVC
│   ├── evaluate.py             # F1 scores, confusion matrix, per-class analysis
│   └── predict.py              # Inference helper used by the dashboard
│
├── app/
│   └── streamlit_app.py        # Live dashboard
│
├── requirements.txt
└── README.md
```

---

## Setup & Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/supportsort.git
cd supportsort

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard lets you:
- Type any support ticket and get live predictions from all three models
- See confidence scores per model
- Explore F1 comparison charts across models
- Browse the test set with misclassification filtering

---

## Dataset

Uses the **20 Newsgroups** dataset (built into Scikit-learn — zero download needed).
Four categories are selected and relabelled as support ticket types:

| Newsgroup | Mapped Label |
|---|---|
| `comp.sys.ibm.pc.hardware` | Technical |
| `talk.politics.misc` | General |
| `sci.med` | Billing (proxy) |
| `rec.sport.hockey` | Account (proxy) |

> For a production version, replace with a real support ticket dataset (e.g., [Kaggle Customer Support](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter)).

---

## Key Learnings

- **LinearSVC outperforms Logistic Regression** on high-dimensional TF-IDF features due to its margin maximisation objective.
- **Per-class F1 analysis** revealed failure modes on overlapping categories, motivating better feature engineering.
- **Stratified train/test splits** were critical for handling class imbalance correctly.
- Classical ML achieves strong performance on short-text tasks without requiring deep learning or GPU resources.

---

## Tech Stack

- **Python 3.10+**
- **Scikit-learn** — TF-IDF vectorisation, Logistic Regression, LinearSVC
- **NLTK** — Text preprocessing, stopword removal
- **Streamlit** — Interactive dashboard
- **Matplotlib / Seaborn** — F1 comparison charts, confusion matrix

---

## Requirements

```
scikit-learn
nltk
streamlit
matplotlib
seaborn
pandas
numpy
```

---

## Author

Your Name — [LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)
