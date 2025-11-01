# -*- coding: utf-8 -*-

"""
Demonstra detecção de anomalias com IsolationForest.
Cria dados com alguns outliers e salva gráfico de dispersão.
"""
import pathlib, numpy as np, matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

OUTPUT = pathlib.Path(__file__).resolve().parents[1]/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.0, scale=1.0, size=(300, 2))
    outliers = rng.normal(loc=6.0, scale=0.5, size=(15, 2))
    X_all = np.vstack([X, outliers])

    iso = IsolationForest(contamination=0.05, random_state=42)
    y_pred = iso.fit_predict(X_all)  # -1 = outlier, 1 = normal

    plt.figure()
    plt.scatter(X_all[y_pred==1,0], X_all[y_pred==1,1], s=20, label="normal")
    plt.scatter(X_all[y_pred==-1,0], X_all[y_pred==-1,1], s=40, marker="x", label="outlier")
    plt.legend(); plt.title("IsolationForest — Anomalias")
    plt.tight_layout()
    plt.savefig(OUTPUT/"04_isolation_forest.png")
    plt.close()
    print("[OK] anomaly_detection_demo concluído. Gráfico em ./output")

if __name__ == "__main__":
    main()
