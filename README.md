# SentimentScope

![Python](https://img.shields.io/badge/Python-3.14-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Neural%20Networks-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Baseline-green)

An end-to-end movie review sentiment analysis project built with recurrent neural networks and a TF-IDF machine-learning baseline.

The project includes:

- A responsive static website for presenting the project
- An interactive Streamlit application for sentiment prediction
- A Jupyter notebook containing model design, training, evaluation, and visualization
- A saved TF-IDF + Logistic Regression app model
- A balanced synthetic dataset containing 50,000 movie reviews

## Live Interfaces

### Static website

Open [website/index.html](website/index.html) directly in a browser, or serve the folder locally:

```powershell
cd website
py -m http.server 5500
```

Visit `http://localhost:5500`.

### Streamlit application

```powershell
py -m pip install -r requirements.txt
py train_app_model.py
py -m streamlit run streamlit_app.py
```

Visit `http://localhost:8501`.

## Dataset

The project uses `IMDB_Synthetic_Reviews_50K.csv`, which contains:

- 50,000 reviews
- 25,000 positive reviews
- 25,000 negative reviews
- Two columns: `review` and `sentiment`

The dataset is synthetic and balanced. Text is cleaned, tokenized, and padded for the neural-network experiments.

## Model Comparison

The notebook compares five architectures:

| Model | Parameters | Epochs | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| ANN baseline | 461,441 | 5 | 100% | 100% | 100% | 100% | 100% |
| SimpleRNN | 326,273 | 15 | 100% | 100% | 100% | 100% | 100% |
| LSTM | 344,897 | 15 | 100% | 100% | 100% | 100% | 100% |
| Stacked LSTM | 357,281 | 15 | 100% | 100% | 100% | 100% | 100% |
| GRU | 338,881 | 15 | 100% | 100% | 100% | 100% | 100% |

Full comparison data is available in [plots/final_model_comparison.csv](plots/final_model_comparison.csv).

> The perfect scores should be interpreted in the context of the balanced synthetic dataset. Performance on real-world or unseen reviews may differ.

## Interactive App Model

The Streamlit app uses a separate deployable baseline:

- TF-IDF unigram and bigram features
- Sublinear term-frequency scaling
- Logistic Regression classifier
- 80/20 stratified train-test split
- 40,000 training samples
- 10,000 test samples
- 100% holdout-test accuracy

The trained pipeline is saved to:

```text
models/sentiment_pipeline.joblib
```

Evaluation metrics are stored in [models/metrics.json](models/metrics.json).

## Project Structure

```text
.
├── IMDB_Synthetic_Reviews_50K.csv
├── sentiment_analysis.ipynb
├── streamlit_app.py
├── train_app_model.py
├── requirements.txt
├── README.md
├── models/
│   ├── sentiment_pipeline.joblib
│   └── metrics.json
├── plots/
│   └── final_model_comparison.csv
└── website/
    ├── index.html
    ├── styles.css
    └── script.js
```

## Notebook Workflow

The [sentiment_analysis.ipynb](sentiment_analysis.ipynb) notebook covers:

1. Dataset loading and cleaning
2. Exploratory data analysis
3. Vocabulary and sequence preparation
4. ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU experiments
5. Training and validation curves
6. Confusion matrices and ROC curves
7. Gradient-flow and sequence-length analysis
8. Error analysis and final model comparison

## Installation

Create a virtual environment and install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

## Technologies

- Python
- TensorFlow and Keras
- scikit-learn
- pandas and NumPy
- Streamlit
- Matplotlib and seaborn
- HTML, CSS, and JavaScript

## License

Add an appropriate license for the dataset and project before public distribution.
