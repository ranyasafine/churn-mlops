"""Quality gate : promeut le modèle en @production seulement s'il dépasse le seuil."""

import json
import sys

import yaml
from mlflow import MlflowClient

min_auc = yaml.safe_load(open("params.yaml"))["gate"]["min_auc"]
m = json.load(open("metrics/metrics.json"))

if m["test_auc"] < min_auc:
    print(f"ÉCHEC : AUC {m['test_auc']} < {min_auc}. Version {m['model_version']} non promue.")
    sys.exit(1)

MlflowClient().set_registered_model_alias(
    "churn_model", "production", str(m["model_version"])
)

print(f"OK : AUC {m['test_auc']} >= {min_auc}. churn_model v{m['model_version']} -> @production")