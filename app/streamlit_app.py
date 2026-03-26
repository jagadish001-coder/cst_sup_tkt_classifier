import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import pandas as pd
from preprocess import load_data, clean_text
from models import (build_lr_pipeline, build_svm_pipeline,
                    train_and_predict, keyword_predict)
from evaluate import get_f1, plot_f1_comparison, plot_confusion_matrix

st.set_page_config(page_title="SupportSort", page_icon="🎫", layout="wide")
st.title("🎫 SupportSort — Customer Support Ticket Classifier")
st.markdown("Classify support tickets using three NLP models and compare their performance.")

# ── Load and train (cached so it only runs once) ──────────────────────────────
@st.cache_resource
def load_and_train():
    X_train, X_test, y_train, y_test = load_data()

    lr_pipeline  = build_lr_pipeline()
    svm_pipeline = build_svm_pipeline()

    lr_preds      = train_and_predict(lr_pipeline,  X_train, X_test, y_train)
    svm_preds     = train_and_predict(svm_pipeline, X_train, X_test, y_train)
    keyword_preds = keyword_predict(X_test)

    results = {
        'Keyword Baseline':          get_f1(y_test, keyword_preds),
        'TF-IDF + Logistic Regression': get_f1(y_test, lr_preds),
        'TF-IDF + LinearSVC':        get_f1(y_test, svm_preds),
    }

    return (X_train, X_test, y_train, y_test,
            lr_pipeline, svm_pipeline,
            lr_preds, svm_preds, keyword_preds,
            results)

with st.spinner("Training models... this takes ~30 seconds on first load."):
    (X_train, X_test, y_train, y_test,
     lr_pipeline, svm_pipeline,
     lr_preds, svm_preds, keyword_preds,
     results) = load_and_train()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Live Predictor", "📊 Model Comparison", "🗂️ Test Set Explorer"])

# ── Tab 1: Live Predictor ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Enter a support ticket")
    user_input = st.text_area("Ticket text", height=120,
                              placeholder="e.g. My hard drive is not being detected by the system...")

    if st.button("Classify"):
        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            cleaned = clean_text(user_input)
            col1, col2, col3 = st.columns(3)

            kw_pred  = keyword_predict([cleaned])[0]
            lr_pred  = lr_pipeline.predict([cleaned])[0]
            svm_pred = svm_pipeline.predict([cleaned])[0]

            col1.metric("Keyword Baseline", kw_pred)
            col2.metric("Logistic Regression", lr_pred)
            col3.metric("LinearSVC", svm_pred)

            # Highlight disagreements
            preds = {kw_pred, lr_pred, svm_pred}
            if len(preds) > 1:
                st.warning(f"⚠️ Models disagree! Predictions: {kw_pred} / {lr_pred} / {svm_pred}")
            else:
                st.success(f"✅ All models agree: **{svm_pred}**")

# ── Tab 2: Model Comparison ───────────────────────────────────────────────────
with tab2:
    st.subheader("Macro F1 Score Comparison")
    col1, col2 = st.columns(2)

    with col1:
        fig_f1 = plot_f1_comparison(results)
        st.pyplot(fig_f1)

    with col2:
        st.subheader("Confusion Matrix")
        model_choice = st.selectbox("Select model", 
                                    ["TF-IDF + LinearSVC", 
                                     "TF-IDF + Logistic Regression",
                                     "Keyword Baseline"])
        pred_map = {
            "TF-IDF + LinearSVC":            svm_preds,
            "TF-IDF + Logistic Regression":  lr_preds,
            "Keyword Baseline":              keyword_preds
        }
        fig_cm = plot_confusion_matrix(y_test, pred_map[model_choice], model_choice)
        st.pyplot(fig_cm)

# ── Tab 3: Test Set Explorer ──────────────────────────────────────────────────
with tab3:
    st.subheader("Browse test set predictions")

    show_disagreements = st.checkbox("Show only model disagreements")

    df = pd.DataFrame({
        'Ticket':               X_test,
        'True Label':           y_test,
        'Keyword':              keyword_preds,
        'Logistic Regression':  lr_preds,
        'LinearSVC':            svm_preds,
    })

    df['Disagreement'] = ~((df['Keyword'] == df['Logistic Regression']) &
                           (df['Logistic Regression'] == df['LinearSVC']))

    if show_disagreements:
        df = df[df['Disagreement']]

    st.dataframe(df.drop(columns='Disagreement').reset_index(drop=True),
                 use_container_width=True)