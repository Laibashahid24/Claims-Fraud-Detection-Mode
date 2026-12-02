import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Synthetic demonstration, not real insurance data.
rng = np.random.default_rng(42)
n = 10000
df = pd.DataFrame({
    'claim_id': np.arange(1, n+1),
    'customer_age': rng.integers(18, 75, n),
    'policy_type': rng.choice(['Auto','Home','Health','Life'], n),
    'incident_type': rng.choice(['Collision','Theft','Fire','Injury'], n),
    'claim_amount': rng.uniform(500, 20000, n).round(2),
    'num_previous_claims': rng.poisson(1.5, n),
    'region': rng.choice(['Ontario','Quebec','Alberta','BC'], n),
})
# Illustrative probabilistic fraud mechanism, not a real risk assessment.
score = -5 + 2.5 * (df.claim_amount / 20000) + 0.65 * df.num_previous_claims + 0.7 * (df.incident_type == 'Theft')
prob = 1 / (1 + np.exp(-score))
df['fraudulent'] = rng.binomial(1, prob)
df.loc[rng.choice(n, 100, replace=False), 'claim_amount'] = np.nan
df.to_csv('claims_data.csv', index=False)

# Clean and engineer features.
df = pd.read_csv('claims_data.csv').drop_duplicates(subset='claim_id')
df.loc[df.claim_amount < 0, 'claim_amount'] = np.nan
df['amount_per_claim'] = df.claim_amount / (1 + df.num_previous_claims)
X = df.drop(columns=['claim_id','fraudulent'])
y = df.fraudulent
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
num = X.select_dtypes(include='number').columns.tolist()
cat = X.select_dtypes(exclude='number').columns.tolist()
models = {'Logistic Regression': LogisticRegression(max_iter=1000), 'Decision Tree': DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=42)}
for name, model in models.items():
    prep = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore'))]), cat),
    ])
    pipeline = Pipeline([('preprocess', prep), ('model', model)])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    print('\n' + name)
    print(classification_report(y_test, pred, digits=3, zero_division=0))
    print('Confusion matrix (labels 0, 1):\n', confusion_matrix(y_test, pred, labels=[0,1]))

