"""Train, evaluate, persist and reuse Sprint 1 network models."""
from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline

LOG = logging.getLogger(__name__)


def _split(X, y, random_state=42):
    counts = pd.Series(y).value_counts()
    stratify = y if len(counts) > 1 and counts.min() >= 2 else None
    return train_test_split(X, y, test_size=0.25, random_state=random_state, stratify=stratify)


def _classifier_candidates(seed=42):
    return {
        "ExtraTrees": ExtraTreesClassifier(n_estimators=180, min_samples_leaf=1, n_jobs=-1,
                                           class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=160, min_samples_leaf=1, n_jobs=-1,
                                               class_weight="balanced_subsample", random_state=seed),
    }


def train_classifiers(X, y, output_dir, reuse=True, random_state=42):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    artifact = out / "network_classifier.joblib"
    if reuse and artifact.exists():
        bundle = joblib.load(artifact)
        saved_classes = {str(c) for c in getattr(bundle.get("pipeline"), "classes_", [])}
        current_classes = {str(c) for c in pd.Series(y).dropna().unique()}
        if (bundle.get("task") == "classification"
                and set(bundle.get("features", [])) == set(X.columns)
                and saved_classes == current_classes):
            return bundle, bundle.get("all_metrics", {bundle.get("name", "saved"): bundle.get("metrics", {})})
    if pd.Series(y).nunique() < 2:
        raise ValueError("Classification needs at least two label classes.")
    X_train, X_test, y_train, y_test = _split(X, y, random_state)
    results = {}
    for name, estimator in _classifier_candidates(random_state).items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "pipeline": pipe,
            "metrics": {"accuracy": float(accuracy_score(y_test, pred)),
                        "precision_weighted": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
                        "recall_weighted": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
                        "f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
                        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
                        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
                        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
                        "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
                        "confusion_matrix": confusion_matrix(y_test, pred, labels=pipe.classes_).tolist(),
                        "classes": [str(c) for c in pipe.classes_]},
            "y_test": y_test, "predictions": pred,
        }
    # CICIDS2017 is strongly imbalanced; select by macro F1 so minority attack
    # classes influence model choice instead of letting BENIGN dominate it.
    best_name = max(results, key=lambda n: results[n]["metrics"]["f1_macro"])
    chosen = results[best_name]
    bundle = {"task": "classification", "name": best_name, "pipeline": chosen["pipeline"],
              "features": list(X.columns), "metrics": chosen["metrics"], "all_metrics": {n:r["metrics"] for n,r in results.items()}}
    joblib.dump(bundle, artifact)
    (out / "network_classifier_metrics.json").write_text(json.dumps(bundle["all_metrics"], indent=2), encoding="utf-8")
    LOG.info("Saved %s classifier to %s", best_name, artifact)
    return bundle, bundle["all_metrics"]


def train_binary_classifier(X, labels, output_dir, reuse=True, random_state=42):
    """Train a persisted benign/malicious classifier from the multiclass labels."""
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    artifact = out / "binary_classifier.joblib"
    y = pd.Series(labels).astype("string").str.strip().map(lambda value: "BENIGN" if str(value).upper() == "BENIGN" else "MALICIOUS")
    if reuse and artifact.exists():
        bundle = joblib.load(artifact)
        if set(bundle.get("features", [])) == set(X.columns):
            return bundle
    X_train, X_test, y_train, y_test = _split(X, y, random_state)
    candidates = {
        "ExtraTrees": ExtraTreesClassifier(n_estimators=120, max_depth=20, min_samples_leaf=2,
                                            class_weight="balanced", n_jobs=-1, random_state=random_state),
        "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=20, min_samples_leaf=2,
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=random_state),
    }
    results = {}
    for name, estimator in candidates.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        pipe.fit(X_train, y_train); pred = pipe.predict(X_test)
        results[name] = {"pipeline": pipe, "metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=pipe.classes_).tolist(),
            "classes": [str(c) for c in pipe.classes_]}, "y_test": y_test, "predictions": pred}
    best = max(results, key=lambda name: results[name]["metrics"]["f1_macro"])
    bundle = {"task": "binary_classification", "name": best, "pipeline": results[best]["pipeline"],
              "features": list(X.columns), "metrics": results[best]["metrics"],
              "all_metrics": {name: item["metrics"] for name, item in results.items()}}
    joblib.dump(bundle, artifact)
    (out / "binary_classifier_metrics.json").write_text(json.dumps(bundle["all_metrics"], indent=2), encoding="utf-8")
    return bundle


def train_duration_regressors(frame, output_dir, reuse=True, random_state=42):
    target = next((c for c in frame.columns if c.strip().lower() == "flow duration"), None)
    if target is None:
        raise ValueError("Flow Duration regression requires a 'Flow Duration' column in CICIDS2017.")
    y = pd.to_numeric(frame[target], errors="coerce")
    feature_frame = frame.drop(columns=[target, "Label"], errors="ignore")
    # Prevent raw entity IDs from acting as memorization shortcuts.
    feature_frame = feature_frame.drop(columns=[c for c in feature_frame if c.strip().lower() in {"flow id","source ip","destination ip","timestamp"}], errors="ignore")
    X = feature_frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    valid = y.notna() & X.notna().any(axis=1)
    X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    artifact = out / "flow_duration_regressor.joblib"
    if reuse and artifact.exists():
        bundle = joblib.load(artifact)
        if bundle.get("task") == "regression" and set(bundle.get("features", [])) == set(X.columns):
            return bundle, bundle.get("all_metrics", {bundle.get("name", "saved"): bundle.get("metrics", {})})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=random_state)
    results = {}
    for name, estimator in {
        "ExtraTrees": ExtraTreesRegressor(n_estimators=80, max_depth=18, min_samples_leaf=4,
                                          n_jobs=-1, random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=80, max_depth=18, min_samples_leaf=4,
                                               n_jobs=-1, random_state=random_state),
    }.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {"pipeline": pipe, "metrics": {"mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))), "r2": float(r2_score(y_test, pred))},
            "y_test": y_test, "predictions": pred}
    best = min(results, key=lambda n: results[n]["metrics"]["mae"])
    selected = results[best]
    bundle = {"task":"regression", "name":best, "pipeline":selected["pipeline"], "features":list(X.columns),
              "metrics":selected["metrics"], "all_metrics":{n:r["metrics"] for n,r in results.items()},
              "evaluation": {"actual": selected["y_test"].tolist(), "predicted": np.asarray(selected["predictions"]).tolist()}}
    joblib.dump(bundle, artifact)
    (out / "flow_duration_metrics.json").write_text(json.dumps(bundle["all_metrics"], indent=2), encoding="utf-8")
    return bundle, bundle["all_metrics"]


def predict(bundle, frame):
    X = frame.reindex(columns=bundle["features"], fill_value=np.nan)
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    estimator = bundle["pipeline"]
    predictions = estimator.predict(X)
    confidence = None
    if hasattr(estimator, "predict_proba"):
        confidence = estimator.predict_proba(X).max(axis=1)
    return predictions, confidence


def explain_prediction(bundle, frame, row_index=0, top_n=10):
    """Provide a readable local explanation from tree feature contributions.

    The explanation is associational feature importance. It is deliberately not
    phrased as causation.
    """
    if len(frame) == 0:
        return {"message": "No record selected."}
    row = frame.iloc[[row_index]].reindex(columns=bundle["features"], fill_value=np.nan)
    row = row.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    pipeline = bundle["pipeline"]
    transformed = pipeline.named_steps["imputer"].transform(row)
    model = pipeline.named_steps["model"]
    values = getattr(model, "feature_importances_", np.zeros(len(bundle["features"])))
    centered = transformed[0] - getattr(model, "_X_offset", np.zeros(transformed.shape[1]))
    contribution = np.abs(centered) * values
    top = pd.DataFrame({"feature": bundle["features"], "value": transformed[0], "importance": contribution})
    top = top.sort_values("importance", ascending=False).head(top_n)
    prediction, confidence = predict(bundle, row)
    return {"prediction": str(prediction[0]), "confidence": None if confidence is None else float(confidence[0]),
            "features": top.to_dict(orient="records"),
            "note": "Features are ranked by an associational tree-importance heuristic and do not establish causation."}


def feature_importance(bundle, top_n=20):
    model = bundle["pipeline"].named_steps["model"]
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return pd.DataFrame({"feature":bundle["features"], "importance":values}).sort_values("importance", ascending=False).head(top_n)
