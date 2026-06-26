import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE

def preprocess(df: pd.DataFrame, test_size=0.2, apply_smote=True):
    # Scale Amount and Time
    scaler = RobustScaler()
    df = df.copy()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    df['Time'] = scaler.fit_transform(df[['Time']])

    X = df.drop('Class', axis=1)
    y = df['Class']

    # Stratified split — preserves fraud ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Train fraud: {y_train.sum()} | Test fraud: {y_test.sum()}")

    if apply_smote:
        print("Applying SMOTE...")
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        print(f"After SMOTE — Train: {len(X_train):,} | "
              f"Fraud: {y_train.sum():,} | Legit: {(y_train==0).sum():,}")

    return X_train, X_test, y_train, y_test, scaler