from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_pipeline.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
DATA_PATH = BASE_DIR / "IMDB_Synthetic_Reviews_50K.csv"

st.set_page_config(
    page_title="SentimentScope",
    page_icon="S",
    layout="wide",
)

st.markdown(
    """
    <style>
    :html, body, [class*="css"] { font-family: "Segoe UI", sans-serif; }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    .hero-title { font-size: 3.2rem; line-height: 1.05; letter-spacing: -2px; margin-bottom: .4rem; }
    .hero-title span { color: #2f7d64; }
    .metric-card { background: #f4f1e8; border-radius: 16px; padding: 18px; }
    .result-positive { color: #2f7d64; font-size: 2.2rem; font-weight: 800; }
    .result-negative { color: #b84d43; font-size: 2.2rem; font-weight: 800; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():
    st.error("The app model has not been trained yet.")
    st.code("python train_app_model.py")
    st.stop()

model = load_model()
metrics = load_metrics()

st.sidebar.title("SentimentScope")
page = st.sidebar.radio("Navigate", ["Review analyzer", "Model results", "Dataset"])
st.sidebar.markdown("---")
st.sidebar.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
st.sidebar.caption("TF-IDF + Logistic Regression")

if page == "Review analyzer":
    st.markdown('<div class="hero-title">Understand every <span>movie review.</span></div>', unsafe_allow_html=True)
    st.write("Enter a review to classify it as positive or negative.")

    col1, col2 = st.columns([1.55, 0.75], gap="large")
    with col1:
        review = st.text_area(
            "Movie review",
            height=180,
            value="The performances were excellent and the story stayed with me long after the credits.",
        )
        if st.button("Analyze sentiment", type="primary", use_container_width=True):
            probability = float(model.predict_proba([review])[0][1])
            label = "Positive" if probability >= 0.5 else "Negative"
            confidence = probability if probability >= 0.5 else 1 - probability
            st.session_state.prediction = (label, confidence)
            st.session_state.probability = probability

    with col2:
        prediction = st.session_state.get("prediction")
        probability = st.session_state.get("probability")
        if prediction:
            label, confidence = prediction
            css_class = "result-positive" if label == "Positive" else "result-negative"
            st.markdown(f'<div class="{css_class}">{label}</div>', unsafe_allow_html=True)
            st.metric("Confidence", f"{confidence:.1%}")
            if probability is not None:
                st.progress(probability if label == "Positive" else 1 - probability)
        else:
            st.info("Your sentiment result will appear here.")

elif page == "Model results":
    st.title("Model performance")
    comparison = pd.DataFrame(
        [
            ["ANN baseline", 461441, 1.0],
            ["SimpleRNN", 326273, 1.0],
            ["LSTM", 344897, 1.0],
            ["Stacked LSTM", 357281, 1.0],
            ["GRU", 338881, 1.0],
        ],
        columns=["Model", "Parameters", "Test accuracy"],
    )
    st.dataframe(comparison, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.bar_chart(comparison.set_index("Model")[["Test accuracy"]])
    c2.metric("App model accuracy", f"{metrics['test_accuracy']:.1%}")
    st.caption("The first table reports the notebook’s deep-learning experiments. The app model is a separately trained TF-IDF baseline.")

elif page == "Dataset":
    st.title("Dataset overview")
    df = load_data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews", f"{len(df):,}")
    c2.metric("Positive", f"{(df['sentiment'] == 'positive').sum():,}")
    c3.metric("Negative", f"{(df['sentiment'] == 'negative').sum():,}")
    st.bar_chart(df["sentiment"].value_counts())
    st.dataframe(df.sample(12, random_state=42), use_container_width=True)
