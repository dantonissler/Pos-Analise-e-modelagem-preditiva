import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
prep = joblib.load('cls_prepared.joblib'); Xtr=prep['Xtr']; ytr=prep['ytr']; Xte=prep['Xte']; yte=prep['yte']
models={'logit':LogisticRegression(max_iter=200, solver='liblinear'),'tree':DecisionTreeClassifier(random_state=42),
        'rf':RandomForestClassifier(n_estimators=300, random_state=42),'svm':SVC(kernel='rbf', probability=True, random_state=42)}
for name, m in models.items():
    m.fit(Xtr,ytr); pred=m.predict(Xte); prob=m.predict_proba(Xte)[:,1]
    print(name.upper()); print(confusion_matrix(yte,pred)); print(classification_report(yte,pred)); print("ROC-AUC:", roc_auc_score(yte,prob))
    joblib.dump(m, f"model_{name}_cls.joblib")
