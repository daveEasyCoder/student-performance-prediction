"""Pass/fail prediction on UCI Student Performance (Portuguese). Run: python train.py"""
import json, os
import joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
os.makedirs("reports", exist_ok=True); os.makedirs("models", exist_ok=True)
df = pd.read_csv("data/student-por.csv", sep=";")
for c in ["G1", "G2", "G3"]:
    df[c] = df[c].astype(int)
y = (df.G3 < 10).astype(int)          # 1 = fail (at risk)

def split(X):
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    return Xtr, Xv, Xte, ytr, yv, yte

def pipe(X, model):
    num = X.select_dtypes("number").columns
    cat = X.columns.difference(num)
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat)])
    return Pipeline([("pre", pre), ("model", model)])

def scores(t, p):
    return dict(accuracy=accuracy_score(t, p), precision=precision_score(t, p, zero_division=0),
                recall=recall_score(t, p), fail_f1=f1_score(t, p), macro_f1=f1_score(t, p, average="macro"))

cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
results, out = [], {}
for features, drop in [("without G1,G2", ["G1", "G2", "G3"]), ("with G1,G2", ["G3"])]:
    X = df.drop(columns=drop)
    Xtr, Xv, Xte, ytr, yv, yte = split(X)
    logit = pipe(X, LogisticRegression(class_weight="balanced", max_iter=2000))
    grid = GridSearchCV(pipe(X, RandomForestClassifier(class_weight="balanced", random_state=SEED)),
                        {"model__n_estimators": [200, 400], "model__max_depth": [3, 5, 8, None],
                         "model__min_samples_leaf": [1, 5, 10]}, scoring="f1_macro", cv=cv, n_jobs=-1)
    models = {"Majority class": pipe(X, DummyClassifier()), "Logistic Regression": logit, "Random Forest": grid}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        for part, A, t in [("train", Xtr, ytr), ("val", Xv, yv), ("test", Xte, yte)]:
            results.append(dict(features=features, model=name, split=part, **scores(t, m.predict(A))))
    pred = grid.predict(Xte)
    out[features] = dict(best=grid.best_params_, cv=grid.best_score_, sizes=[len(ytr), len(yv), len(yte)],
                         fails=[int(ytr.sum()), int(yv.sum()), int(yte.sum())],
                         cm={n: confusion_matrix(yte, m.predict(Xte)).tolist() for n, m in models.items()})
    if features == "without G1,G2":
        joblib.dump(grid.best_estimator_, "models/model.joblib")
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        for a, n in zip(ax, ["Logistic Regression", "Random Forest"]):
            ConfusionMatrixDisplay.from_predictions(yte, models[n].predict(Xte), display_labels=["Pass", "Fail"],
                                                    ax=a, cmap="Greens", colorbar=False)
            a.set_title(n)
        plt.tight_layout(); plt.savefig("reports/confusion.png", dpi=180); plt.close()
        best = grid.best_estimator_
        imp = pd.Series(best["model"].feature_importances_, index=best["pre"].get_feature_names_out())
        out["importance"] = imp.nlargest(8).round(3).to_dict()
        miss = Xte[(pred == 0) & (yte == 1)]; hit = Xte[(pred == 1) & (yte == 1)]
        out["errors"] = {n: dict(n=len(a), failures=a.failures.mean(), absences=a.absences.mean(),
                                 studytime=a.studytime.mean()) for n, a in [("missed", miss), ("caught", hit)]}

pd.DataFrame(results).round(3).to_csv("reports/results.csv", index=False)

fig, ax = plt.subplots(2, 3, figsize=(10, 6))
for a, c in zip(ax.flat, ["G3", "absences", "studytime", "failures", "age"]):
    df[c].value_counts().sort_index().plot.bar(ax=a, title=c, color="#4a7c59")
y.map({0: "Pass", 1: "Fail"}).value_counts().plot.bar(ax=ax.flat[5], title="class", color="#4a7c59")
plt.tight_layout(); plt.savefig("reports/eda.png", dpi=180); plt.close()
out["eda"] = dict(rows=len(df), cols=df.shape[1], fail=int(y.sum()), missing=int(df.isna().sum().sum()),
                  duplicates=int(df.duplicated().sum()), numeric=int(df.select_dtypes("number").shape[1]),
                  corr=df.select_dtypes("number").corr().G3.drop("G3").sort_values(key=abs, ascending=False).round(2).head(8).to_dict(),
                  describe=df[["age","absences","studytime","failures","G3"]].describe().round(2).to_dict())
json.dump(out, open("reports/summary.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float)); print(pd.DataFrame(results).round(3).to_string(index=False))
