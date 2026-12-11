# SentimentScope

A sentiment-analysis project with a static presentation website and an interactive Streamlit app.

## Static website

Open `website/index.html` in a browser.

## Streamlit app

From this folder:

```powershell
py -m pip install -r requirements.txt
py train_app_model.py
py -m streamlit run streamlit_app.py
```

The app trains a TF-IDF + Logistic Regression baseline on `IMDB_Synthetic_Reviews_50K.csv` and saves it in `models/sentiment_pipeline.joblib`.
