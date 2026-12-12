# Income Predictor API (FastAPI)
1. Run Adult_Income_fixed.ipynb -> it creates models/income_model.pkl (put it in this project's models/ folder).
2. pip install -r requirements.txt   (same scikit-learn version you trained with)
3. uvicorn app.main:app --reload   -> http://127.0.0.1:8000  (docs: /docs)
Colors: pink accent on black/white (follows the system theme, plus a toggle button). Edit the :root blocks at the top of app/static/index.html.
Endpoint: POST /api/predict/income  {"values": {...}}
