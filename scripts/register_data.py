"""Upload the raw CSV to the workspace and register it as a versioned Data asset."""
from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Data
from azure.identity import AzureCliCredential

ml_client = MLClient.from_config(credential=AzureCliCredential(), path=".")

raw_data = Data(
    name="credit-default-raw",
    version="1",
    type=AssetTypes.URI_FILE,            # a single file
    path="data/raw/credit_default.csv",  # local path -> SDK uploads it to workspaceblobstore
    description="UCI Default of Credit Card Clients (30k rows) in .csv format, uncleaned.",
)
created = ml_client.data.create_or_update(raw_data)
print(f"Registered {created.name}:{created.version} -> {created.path}")

# Input(type="uri_file", path="azureml:credit-default-raw:1")