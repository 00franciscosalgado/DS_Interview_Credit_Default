"""Quick check that the Azure ML SDK can reach the workspace in config.json. Read-only."""
import base64
import json

from azure.ai.ml import MLClient
from azure.identity import AzureCliCredential

credential = AzureCliCredential()
token = credential.get_token("https://management.azure.com/.default").token
claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))  # JWT payload
print(f"Signed in as : {claims.get('upn') or claims.get('unique_name') or claims.get('email')}")
print(f"Tenant       : {claims['tid']}")

ml_client = MLClient.from_config(credential=credential, path=".")
ws = ml_client.workspaces.get(ml_client.workspace_name)
print(f"Workspace    : {ws.name} ({ws.location})")
print(f"Resource grp : {ml_client.resource_group_name}")
print(f"Datastore    : {ml_client.datastores.get_default().name}")
print(f"Computes     : {[c.name for c in ml_client.compute.list()]}")
