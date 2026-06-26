import os
import shap
import pickle
import matplotlib.pyplot as plt
import pandas as pd

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'reports')
MODELS_DIR  = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

def generate_shap(X_test: pd.DataFrame, n_samples=500):
    """Generate SHAP summary plot for XGBoost model."""
    os.makedirs(REPORTS_DIR, exist_ok=True)

    with open(os.path.join(MODELS_DIR, 'xgb_model.pkl'), 'rb') as f:
        xgb = pickle.load(f)

    # Sample for speed (SHAP on full test set is slow)
    X_sample = X_test.sample(n=min(n_samples, len(X_test)), random_state=42)

    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_sample)

    # Summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'shap_summary.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print("SHAP summary plot saved to reports/shap_summary.png")