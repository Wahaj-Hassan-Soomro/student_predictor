"""Predict whether a student passes, from attendance, study hours and test marks."""
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def make_data(n=600, seed=42):
    """Synthetic data. Replace with pd.read_csv('your_file.csv')."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({"attendance": r.uniform(40, 100, n),
                       "study_hours": r.uniform(0, 30, n),
                       "midterm": r.uniform(20, 100, n)})
    score = .3*df.attendance + .8*df.study_hours + .4*df.midterm + r.normal(0, 8, n)
    df["passed"] = (score > 57).astype(int)
    return df

df = make_data()
X, y = df.drop(columns="passed"), df["passed"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
models = {
    "Baseline (majority class)": DummyClassifier(),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Random forest": RandomForestClassifier(random_state=42),
}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"\n{name}: accuracy {accuracy_score(y_te, pred):.2f}")
    print(classification_report(y_te, pred, zero_division=0))
