# -*- coding: utf-8 -*-

"""
Pipeline básico em 7 etapas (dados → visualização → preparação → treino/avaliação
→ otimização → "distribuição"). Usa o dataset Breast Cancer do scikit‑learn.
Artefatos e gráficos vão para ./output.
"""
import os, json, joblib, pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay, auc, roc_curve

OUTPUT = pathlib.Path(__file__).resolve().parents[1]/"output"
OUTPUT.mkdir(exist_ok=True, parents=True)

def main():
    # 1) Análise do problema de negócio (ex.: diagnóstico binário) — documentação no README

    # 2) Obtenção dos dados
    data = load_breast_cancer(as_frame=True)
    X = data.frame.drop(columns=["target"])
    y = data.frame["target"]

    # 3) Visualização (rápida)
    corr = X.corr(numeric_only=True)
    plt.figure()
    plt.imshow(corr, aspect="auto")
    plt.title("Correlação (features)")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(OUTPUT/"01_correlacao_features.png")
    plt.close()

    # 4) Preparação (split + padronização no pipeline)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # 5) Treinamento e avaliação (pipeline)
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", LogisticRegression(max_iter=500, solver="liblinear"))
    ])

    # 6) Otimização (grid de hiperparâmetros simples)
    grid = {
        "clf__C": [0.1, 1.0, 10.0],
        "clf__penalty": ["l1", "l2"],
    }
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=5, n_jobs=-1)
    gs.fit(X_train, y_train)

    y_pred = gs.predict(X_test)
    y_proba = gs.predict_proba(X_test)[:,1]

    report = classification_report(y_test, y_pred, output_dict=True)
    (OUTPUT/"01_classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend()
    plt.title("ROC")
    plt.tight_layout()
    plt.savefig(OUTPUT/"01_roc.png")
    plt.close()

    # Matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title("Matriz de Confusão")
    plt.colorbar()
    for (i,j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha='center', va='center')
    plt.tight_layout()
    plt.savefig(OUTPUT/"01_confusion_matrix.png")
    plt.close()

    # 7) "Distribuição" — persistir modelo final
    joblib.dump(gs.best_estimator_, OUTPUT/"model_breast_cancer.joblib")
    meta = {
        "best_params": gs.best_params_,
        "best_score_f1_cv": float(gs.best_score_),
        "roc_auc_test": float(roc_auc)
    }
    (OUTPUT/"01_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("[OK] pipeline_basic concluído. Artefatos em ./output")

if __name__ == "__main__":
    main()
