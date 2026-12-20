"""Load the champion model by name and predict for five customers. No run ID or file name needed."""

# MLflow finds and loads the model
import mlflow

# the data, only to have some customers to predict for
from churn import LAB, load_split

# the name in the registry, and the alias that marks the model in use
MODEL_NAME, ALIAS = "churn-model", "champion"

# tell MLflow where the records are
mlflow.set_tracking_uri(f"sqlite:///{LAB / 'mlflow.db'}")
# ask the registry which version is the champion now
version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
# print where this model comes from
print(f"{MODEL_NAME}@{ALIAS} is version {version.version}, from run {version.run_id}")

# load the model by its alias
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
# take five customers the model was not trained on
customers = load_split()[1].head(5)
# the chance of leaving for each one
chances = model.predict_proba(customers)[:, 1]
# print one line per customer
for customer_id, chance in zip(customers["customerID"], chances, strict=True):
    print(f"{customer_id}: {chance:.0%} chance of leaving")
