import json
import os
import subprocess

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml

from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.preprocessing import FEATURES, TARGET, build_model, clean_data


PARAMS = yaml.safe_load(open("params.yaml"))["train"]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip()
    except Exception:
        return "unknown"


def data_md5() -> str:
    """Hash DVC du dataset : relie le modèle à la version exacte des données."""
    try:
        meta = yaml.safe_load(open("data/raw.csv.dvc"))
        return meta["outs"][0]["md5"]
    except Exception:
        return "unknown"


def latest_version(run_id: str) -> int:
    """Numéro de version créé dans le Registry par ce run."""
    versions = MlflowClient().search_model_versions(f"run_id='{run_id}'")
    return int(versions[0].version)


def main():
    df = clean_data(pd.read_csv("data/raw.csv"))

    X, y = df[FEATURES], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["seed"],
        stratify=y
    )

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }

        with mlflow.start_run(
            nested=True,
            run_name=f"trial-{trial.number}"
        ):
            auc = cross_val_score(
                build_model(**params),
                X_train,
                y_train,
                cv=3,
                scoring="roc_auc"
            ).mean()

            mlflow.log_params(params)
            mlflow.log_metric("cv_auc", auc)

        return auc

    mlflow.set_experiment("churn-optuna")

    with mlflow.start_run(run_name="optuna-search") as run:

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=PARAMS["seed"]
            )
        )

        study.optimize(
            objective,
            n_trials=PARAMS["n_trials"]
        )

        model = build_model(**study.best_params).fit(
            X_train, y_train
        )

        test_auc = roc_auc_score(
            y_test,
            model.predict_proba(X_test)[:, 1]
        )

        mlflow.log_params(study.best_params)

        mlflow.log_metrics({
            "best_cv_auc": study.best_value,
            "test_auc": test_auc
        })

        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_md5": data_md5()
        })

        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="churn_model",
            input_example=X_test.head(3),
        )

        metrics = {
            "test_auc": round(test_auc, 4),
            "best_cv_auc": round(study.best_value, 4),
            "run_id": run.info.run_id,
            "model_version": latest_version(run.info.run_id)
        }

        os.makedirs("metrics", exist_ok=True)

        json.dump(
            metrics,
            open("metrics/metrics.json", "w"),
            indent=2
        )

        print(
            f"AUC test = {test_auc:.4f} | "
            f"version enregistrée = {metrics['model_version']}"
        )


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main()