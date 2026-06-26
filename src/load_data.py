import os
import pandas as pd

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'creditcard.csv')

def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
        )
    
    df=pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} transactions")
    print(f"Fraud: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    print(f"Legit: {(df['Class']==0).sum():,}")
    return df
