"""Train and compare two churn models.

Why two models?
- Logistic Regression: simple baseline, easy to explain.
- Random Forest: many decision trees, usually stronger on tabular data.

Categorical text columns are one-hot encoded and numeric columns are scaled
inside a scikit-learn Pipeline, so the same steps apply to new customers.
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_data, split_features_target
except ImportError:  # when imported as src.train_model from the dashboard
    from src.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_data, split_features_target


def build_pipeline(model) -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def evaluate(name, model, X_test, y_test):
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
    }


def train_all():
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced_subsample")
        ),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate(name, model, X_test, y_test))
    return models, results, df


if __name__ == "__main__":
    _, results, df = train_all()
    print(f"Dataset: {len(df)} customers, churn rate {100 * (df['Churn'] == 'Yes').mean():.1f}%")
    for row in results:
        print(
            f"{row['model']}: accuracy={row['accuracy']:.3f} precision={row['precision']:.3f} "
            f"recall={row['recall']:.3f} f1={row['f1']:.3f} roc_auc={row['roc_auc']:.3f}"
        )
