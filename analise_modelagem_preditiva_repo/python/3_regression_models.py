import joblib, math
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
prep = joblib.load('reg_prepared.joblib'); Xtr=prep['Xtr']; ytr=prep['ytr']; Xte=prep['Xte']; yte=prep['yte']
models={'ols':LinearRegression(),'lasso':LassoCV(cv=5, random_state=42),'rf':RandomForestRegressor(n_estimators=300, random_state=42)}
for name, m in models.items():
    m.fit(Xtr, ytr); pred=m.predict(Xte)
    rmse=math.sqrt(mean_squared_error(yte,pred)); mae=mean_absolute_error(yte,pred); r2=r2_score(yte,pred)
    print(f"{name}: RMSE={rmse:.3f} MAE={mae:.3f} R2={r2:.3f}")
    joblib.dump(m, f"model_{name}_reg.joblib")
