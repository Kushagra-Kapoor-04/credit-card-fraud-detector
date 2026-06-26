import pickle, os
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

def train_models(X_train, y_train):
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    with open(os.path.join(MODELS_DIR, 'rf_model.pkl'), 'wb') as f:
        pickle.dump(rf, f)
    print("Random Forest saved.")

    # XGBoost
    print("Training XGBoost...")
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=ratio,
        random_state=42,
        eval_metric='aucpr',
        verbosity=0
    )
    xgb.fit(X_train, y_train)
    with open(os.path.join(MODELS_DIR, 'xgb_model.pkl'), 'wb') as f:
        pickle.dump(xgb, f)
    print("XGBoost saved.")

    print("All models saved to models/")
    return rf, xgb