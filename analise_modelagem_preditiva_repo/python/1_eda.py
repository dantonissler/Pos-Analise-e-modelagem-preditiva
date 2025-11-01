import pandas as pd, seaborn as sns, matplotlib.pyplot as plt
reg = pd.read_csv('data/synthetic_regression.csv'); cls = pd.read_csv('data/synthetic_classification.csv')
print(reg.describe()); print(cls['target'].value_counts(normalize=True))
sns.histplot(reg['y'], bins=30); plt.title('Distribuição de y'); plt.show()
sns.countplot(x='target', data=cls); plt.title('Distribuição de classes'); plt.show()
