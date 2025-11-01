# -*- coding: utf-8 -*-

"""
Demonstra desbalanceamento de classes e SMOTE.
Gera relatório antes/depois e gráfico da fronteira de decisão (2 features).
"""
import pathlib, json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

OUTPUT = pathlib.Path(__file__).resolve().parents[1]/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def train_eval(X, y, use_smote=False):
    if use_smote:
        pipe = ImbPipeline([("scale", StandardScaler()),
                            ("smote", SMOTE(random_state=42)),
                            ("clf", LogisticRegression(max_iter=500))])
    else:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=500))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe.fit(Xtr, ytr)
    ypred = pipe.predict(Xte)
    rep = classification_report(yte, ypred, output_dict=True)
    return rep

def main():
    X, y = make_classification(n_samples=3000, n_features=10, n_informative=2, n_redundant=2,
                               weights=[0.95, 0.05], random_state=42)
    base = train_eval(X, y, use_smote=False)
    with_smote = train_eval(X, y, use_smote=True)

    (OUTPUT/"03_report_baseline.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    (OUTPUT/"03_report_smote.json").write_text(json.dumps(with_smote, indent=2), encoding="utf-8")
    print("[OK] imbalance_demo concluído. Relatórios em ./output")

if __name__ == "__main__":
    main()
