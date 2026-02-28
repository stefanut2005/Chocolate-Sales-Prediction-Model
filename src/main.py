from pathlib import Path

from clean_data import clean_data
from eda import eda
from features import create_features  # Importăm logica de transformare
from train import train_model        # Importăm logica de antrenare
import pandas as pd
from evaluate import evaluate_model

# 1. Încărcare și Curățare
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "ChocolateSales.csv"

df = pd.read_csv(RAW_PATH)
processed_df = clean_data(df)

# 2. Analiză Exploratorie (Salvează graficele în reports/figures)
eda(processed_df)

# 3. Feature Engineering
# Transformăm coloanele text în One-Hot Encoding și extragem trăsăturile datei
X, y = create_features(processed_df)

# 4. Antrenare și Predicție
# Modelul va folosi un split bazat pe timp (80% train / 20% test)
model, X_test, y_test = train_model(X, y)

# 5. Afișare rezultate finale
print("\n--- Rezultate Predicție pe setul de Test ---")
predictions = model.predict(X_test)

error_analysis_df = evaluate_model(model, X_test, y_test, processed_df)

# Creăm un tabel mic de comparație pentru primele 10 rânduri din test
results_comparison = pd.DataFrame({
    'Real (Amount)': y_test.values,
    'Predicție (Amount)': predictions
}).head(10)

print(results_comparison)
