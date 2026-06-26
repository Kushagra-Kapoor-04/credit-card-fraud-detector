import os, sys

from openai import models
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.load_data import load_data
from src.preprocess import preprocess
from src.train import train_models
from src.evaluate import evaluate
from src.explain import generate_shap

def main():
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    print("Step 1/5 — Loading data...")
    df = load_data()

    print("\nStep 2/5 — Preprocessing + SMOTE...")
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    print("\nStep 3/5 — Training models...")
    rf, xgb = train_models(X_train, y_train)

    print("\nStep 4/5 — Evaluating...")
    evaluate({'Random Forest': rf, 'XGBoost': xgb}, X_test, y_test)
    models = {'Random Forest': rf}
    if xgb is not None:
        models['XGBoost'] = xgb
    evaluate(models, X_test, y_test)
    print("\nStep 5/5 — Generating SHAP explanations...")
    generate_shap(X_test)

    print("\nDone. Run: uvicorn app:app --reload")

if __name__ == '__main__':
    main()