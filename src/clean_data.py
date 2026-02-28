import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def clean_data(df):
    cols_text = df.select_dtypes(include=['object']).columns
    for col in cols_text:
        df[col] = df[col].str.lower()

    df['Sales Person'] = df['Sales Person'].str.replace(" ", "_", regex = False)

    df['Country'] = df['Country'].str.replace(" ", "_", regex = False)

    df['Product'] = df['Product'].str.replace(" & ", "_", regex = False) 
    df['Product'] = df['Product'].str.replace(" ", "_", regex = False) 

    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors="coerce")

    df['Amount'] = df['Amount'].str.replace("$", "", regex = False)
    df['Amount'] = df['Amount'].str.replace(",", "", regex = False)
    df['Amount'] = pd.to_numeric(df['Amount'], errors="coerce")

    df['Boxes Shipped'] = pd.to_numeric(df['Boxes Shipped'], errors="coerce")

    df.to_csv(BASE_DIR / "data" / "processed" / "ChocolateSales.csv", index=False)
    
    return df
