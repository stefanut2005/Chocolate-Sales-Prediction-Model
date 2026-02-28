import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"

def evaluate_model(model, X_test, y_test, processed_df):
    predictions = model.predict(X_test)
    
    # 1. Metricile de bază
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    
    print(f"\n--- Statistici Evaluare ---")
    print(f"MAE: {mae:.2f}$ | RMSE: {rmse:.2f}$ | R2: {r2:.4f}")

    # 2. Error Slicing (Analiza pe grupuri)
    # Reconstruim contextul categoriilor pentru setul de test
    results = X_test.copy()
    results['Real'] = y_test
    results['Pred'] = predictions
    results['Abs_Error'] = np.abs(results['Real'] - results['Pred'])
    
    # Adăugăm înapoi coloanele originale pentru grupare (Product, Country)
    # Folosim indexul pentru a alinia datele din processed_df cu X_test
    results['Product'] = processed_df.loc[X_test.index, 'Product']
    results['Country'] = processed_df.loc[X_test.index, 'Country']

    print("\n--- Unde greșește modelul cel mai mult? (Top 5 MAE per Produs) ---")
    error_per_product = results.groupby('Product')['Abs_Error'].mean().sort_values(ascending=False)
    print(error_per_product.head(5))

    # 3. Permutation Importance (Mai robust decât feature_importances_)
    print("\nCalculare Permutation Importance (poate dura puțin)...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    
    plt.figure(figsize=(10, 8))
    sorted_idx = perm_importance.importances_mean.argsort()[-10:]
    plt.barh(X_test.columns[sorted_idx], perm_importance.importances_mean[sorted_idx], color='teal')
    plt.title('Top 10 Permutation Importance (Impact asupra Scăderii Scorului)')
    plt.savefig(FIGURES_DIR / "permutation_importance.png")
    plt.close()

    # 4. Vizualizarea distribuției erorii
    plt.figure(figsize=(10, 6))
    sns.histplot(results['Real'] - results['Pred'], kde=True, color='purple')
    plt.title('Distribuția Reziduurilor (Erorilor)')
    plt.xlabel('Eroare (Real - Predicție)')
    plt.savefig(FIGURES_DIR / "error_distribution.png")
    plt.close()

    return results
