import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "reports" / "figures"

def eda(df):
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Pie Chart - Cota de vânzări per Țară
    plt.figure(figsize=(8, 8))
    country_revenue = df.groupby('Country')['Amount'].sum()
    country_revenue.plot.pie(autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
    plt.title('Distribuția Venitului pe Țări')
    plt.ylabel('') # Scoatem label-ul de pe axa Y care arată urât la Pie
    plt.savefig(FIGURES_DIR / 'country_distribution_pie.png')
    plt.close()

    # 2. Box Plot - Distribuția sumelor per Produs (detectare outliers)
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=df, x='Amount', y='Product', hue='Product', palette='magma', legend=False)
    plt.title('Distribuția și Outliers pentru fiecare Produs')
    plt.xlabel('Sumă ($)')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'product_outliers_boxplot.png')
    plt.close()

    # 3. Evoluția Vânzărilor (Săptămânal cu axa X detaliată)
    fig, ax = plt.subplots(figsize=(14, 7))
    ts = df.groupby(df['Date'].dt.to_period("W"))['Amount'].sum()
    ts.index = ts.index.to_timestamp()
    sns.lineplot(x=ts.index, y=ts.values, marker='o', markersize=4, ax=ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1)) # Acum am pus interval=1 pentru și mai multe date
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.title('Evoluția Vânzărilor Detaliată')
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'revenue_trend.png')
    plt.close()
