import joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
cls = pd.read_csv('data/synthetic_classification.csv')
X=cls.drop('target',axis=1); y=cls['target']
pipe = Pipeline([('scaler', StandardScaler()), ('rf', RandomForestClassifier(n_estimators=300, random_state=42))])
pipe.fit(X,y); joblib.dump(pipe, 'pipeline_cls_rf.joblib'); print("Pipeline salvo.")
