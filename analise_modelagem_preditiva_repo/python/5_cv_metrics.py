import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
reg = pd.read_csv('data/synthetic_regression.csv'); Xr=reg.drop('y',axis=1); yr=reg['y']
scores = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), Xr, yr, cv=KFold(5, shuffle=True, random_state=42), scoring='r2')
print("R2:", scores, "Mean:", scores.mean())
cls = pd.read_csv('data/synthetic_classification.csv'); Xc=cls.drop('target',axis=1); yc=cls['target']
scores = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, solver='liblinear')), Xc, yc, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='roc_auc')
print("ROC-AUC:", scores, "Mean:", scores.mean())
