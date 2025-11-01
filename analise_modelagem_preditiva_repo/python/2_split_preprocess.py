import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
reg = pd.read_csv('data/synthetic_regression.csv'); Xr=reg.drop('y',axis=1); yr=reg['y']
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=42)
scaler_r = StandardScaler().fit(Xr_tr)
joblib.dump({'Xtr':scaler_r.transform(Xr_tr),'ytr':yr_tr,'Xte':scaler_r.transform(Xr_te),'yte':yr_te,'scaler':scaler_r}, 'reg_prepared.joblib')
cls = pd.read_csv('data/synthetic_classification.csv'); Xc=cls.drop('target',axis=1); yc=cls['target']
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)
scaler_c = StandardScaler().fit(Xc_tr)
joblib.dump({'Xtr':scaler_c.transform(Xc_tr),'ytr':yc_tr,'Xte':scaler_c.transform(Xc_te),'yte':yc_te,'scaler':scaler_c}, 'cls_prepared.joblib')
