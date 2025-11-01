# -*- coding: utf-8 -*-

"""
Demonstra 3 abordagens de seleção de atributos:
- Filtro: SelectKBest (ANOVA F)
- Wrapper: RFE
- Embutida: RandomForest (importância)
"""
import json, pathlib, numpy as np, pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

OUTPUT = pathlib.Path(__file__).resolve().parents[1]/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def main():
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns=["target"])
    y = data.frame["target"]

    # Filtro
    sk = SelectKBest(score_func=f_classif, k=10).fit(X, y)
    filter_top = list(X.columns[sk.get_support()])

    # Wrapper
    rfe = RFE(LogisticRegression(max_iter=500, solver="liblinear"), n_features_to_select=10).fit(X, y)
    wrapper_top = list(X.columns[rfe.support_])

    # Embutida
    rf = RandomForestClassifier(n_estimators=300, random_state=42).fit(X, y)
    importances = rf.feature_importances_
    embedded_top = list(X.columns[np.argsort(importances)[::-1][:10]])

    summary = {
        "filter_SelectKBest_top10": filter_top,
        "wrapper_RFE_top10": wrapper_top,
        "embedded_RandomForest_top10": embedded_top
    }
    (OUTPUT/"05_feature_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[OK] feature_selection_demo concluído. Resumo em ./output")

if __name__ == "__main__":
    main()
