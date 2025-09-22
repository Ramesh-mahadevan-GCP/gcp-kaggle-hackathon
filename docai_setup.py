# docai_setup.py
import re
import json
import time
import logging
from typing import List, Tuple

import pandas as pd
from google.auth import default
from googleapiclient import discovery
from google.api_core.exceptions import Conflict
from google.cloud import storage, resourcemanager_v3
from google.cloud import documentai_v1 as documentai


logger = logging.getLogger(__name__)

from google.cloud import resourcemanager_v3
from google.iam.v1 import iam_policy_pb2
from google.iam.v1 import policy_pb2 as iam_policy # Use this for the Binding object
from google.api_core.exceptions import GoogleAPIError

def grant_vertex_ai_user_role(project_id: str):
    """
    Grants the Vertex AI User role to the BigQuery Connection service account.
    """
    # Define the required role and get the project number
    role = "roles/aiplatform.user"
    project_number = get_project_number(project_id)
    service_account = f"serviceAccount:bqcx-{project_number}-i25f@gcp-sa-bigquery-condel.iam.gserviceaccount.com"
    project_resource_name = f"projects/{project_id}"

    # Initialize the clients
    resource_manager_client = resourcemanager_v3.ProjectsClient()

    # Get the current IAM policy for the project
    try:
        get_policy_request = iam_policy_pb2.GetIamPolicyRequest(
            resource=project_resource_name
        )
        current_policy = resource_manager_client.get_iam_policy(request=get_policy_request)
    except GoogleAPIError as e:
        print(f"Error retrieving IAM policy: {e}")
        return

    # Add the binding for the service account and role
    new_binding = iam_policy.Binding(role=role, members=[service_account])
    current_policy.bindings.append(new_binding)
    
    # Set the updated IAM policy for the project
    try:
        set_policy_request = iam_policy_pb2.SetIamPolicyRequest(
            resource=project_resource_name,
            policy=current_policy
        )
        resource_manager_client.set_iam_policy(request=set_policy_request)
        print(f"Successfully granted role '{role}' to member '{service_account}' on project '{project_id}'.")
    except GoogleAPIError as e:
        print(f"Error setting IAM policy: {e}")
        return


def enable_docai_api(project_id: str) -> None:
    """
    Enable Document AI API for the project. Idempotent.
    """
    credentials, _ = default()
    service = discovery.build("serviceusage", "v1", credentials=credentials)
    request = service.services().enable(
        name=f"projects/{project_id}/services/documentai.googleapis.com"
    )
    try:
        _ = request.execute()
    except Conflict:
        # already enabled - no action
        pass


def get_project_number(project_id: str) -> str:
    """Return numeric project number for a given project_id."""
    client = resourcemanager_v3.ProjectsClient()
    project = client.get_project(name=f"projects/{project_id}")
    return project.name.split("/")[-1]


def grant_bucket_access_for_compute_and_docai(
    project_id: str, bucket_name: str, location: str = "us"
) -> Tuple[str, str]:
    """
    Grant bucket-level roles to the DocAI service account and the Compute default SA.
    Returns (docai_service_account, compute_service_account).

    NOTE: this updates the bucket IAM policy only (resource-level).
    """
    storage_client = storage.Client(project=project_id)
    bucket = storage_client.bucket(bucket_name)

    # Request a policy with version 3 (support conditions if present)
    policy = bucket.get_iam_policy(requested_policy_version=3)

    project_number = get_project_number(project_id)
    docai_sa = f"service-{project_number}@gcp-sa-prod-dai-core.iam.gserviceaccount.com"
    compute_sa = f"{project_number}-compute@developer.gserviceaccount.com"

    # Pairs of (service_account_email, role) to ensure on bucket
    bindings_to_add = [
        (docai_sa, "roles/storage.objectAdmin"),
        (compute_sa, "roles/storage.objectAdmin"),
    ]

    updated = False
    for sa, role in bindings_to_add:
        member = f"serviceAccount:{sa}"
        found_role = False

        for binding in policy.bindings:
            if binding.get("role") == role:
                # members can sometimes be a set; normalize to list
                members = binding.get("members", [])
                if isinstance(members, set):
                    members = list(members)
                    binding["members"] = members
                if member not in members:
                    members.append(member)
                    updated = True
                found_role = True
                break

        if not found_role:
            # role not present; add new binding
            policy.bindings.append({"role": role, "members": [member]})
            updated = True

    if updated:
        # set_iam_policy uses the etag from `policy`, so we simply set it back
        bucket.set_iam_policy(policy)

    return docai_sa, compute_sa


def get_or_create_processor(
    project_id: str, location: str, processor_display_name: str
) -> str:
    """
    Return the processor_id for a processor with the given display name.
    If not exists, create one.
    """
    client_options = {"api_endpoint": f"{location}-documentai.googleapis.com"}
    client = documentai.DocumentProcessorServiceClient(client_options=client_options)
    parent = f"projects/{project_id}/locations/{location}"

    for proc in client.list_processors(parent=parent):
        if proc.display_name == processor_display_name:
            return proc.name.split("/")[-1]

    proc_obj = documentai.Processor(
        display_name=processor_display_name,
        type_="FORM_PARSER_PROCESSOR",
    )
    created = client.create_processor(parent=parent, processor=proc_obj)
    return created.name.split("/")[-1]


def process_documents(
    processor_id: str,
    uris: List[str],
    project_id: str,
    bucket_name: str,
    location: str = "us",
    output_prefix: str = "doc_read",
    timeout: int = 600,
) -> Tuple[str, documentai.types.BatchProcessMetadata]:
    """
    Batch-process a list of GCS URIs with a Document AI processor.
    Returns (operation_name, metadata).
    """
    client_options = {"api_endpoint": f"{location}-documentai.googleapis.com"}
    client = documentai.DocumentProcessorServiceClient(client_options=client_options)
    name = f"projects/{project_id}/locations/{location}/processors/{processor_id}"

    gcs_documents_list = [
        documentai.GcsDocument(gcs_uri=uri, mime_type="application/pdf") for uri in uris
    ]
    input_config = documentai.BatchDocumentsInputConfig(
        gcs_documents=documentai.GcsDocuments(documents=gcs_documents_list)
    )

    gcs_output_config = documentai.DocumentOutputConfig.GcsOutputConfig(
        gcs_uri=f"gs://{bucket_name}/{output_prefix}/"
    )
    output_config = documentai.DocumentOutputConfig(gcs_output_config=gcs_output_config)

    request = documentai.BatchProcessRequest(
        name=name, input_documents=input_config, document_output_config=output_config
    )

    operation = client.batch_process_documents(request=request)
    # wait for completion
    _ = operation.result(timeout=timeout)

    # wrap metadata using the client helper
    metadata = documentai.BatchProcessMetadata(operation.metadata)
    # operation.operation.name contains the long-running operation name (consistent with prior code)
    return operation.operation.name, metadata


def extract_results(
    df_docs: pd.DataFrame,
    metadata: documentai.types.BatchProcessMetadata,
    project_id: str,
    bucket_name: str,
    output_prefix: str = "doc_read",
) -> pd.DataFrame:
    """
    Given df_docs (with columns: application_id, bank_statement_uri) and operation metadata,
    parse Document AI JSON outputs and return a DataFrame with extracted fields.
    """
    results = []
    storage_client = storage.Client(project=project_id)
    output_bucket = storage_client.bucket(bucket_name)

    # Build mapping input_uri -> output_gcs_destination
    input_to_output = {}
    for status in metadata.individual_process_statuses:
        input_uri = status.input_gcs_source
        output_uri = status.output_gcs_destination
        if input_uri and output_uri:
            input_to_output[input_uri] = output_uri.rstrip("/")

    # Build URI -> application_id map (expected column name 'bank_statement_uri')
    uri_to_app_id = df_docs.set_index("bank_statement_uri")["application_id"].to_dict()

    for input_uri, output_uri in input_to_output.items():
        app_id = uri_to_app_id.get(input_uri)
        if not app_id:
            # skip outputs we cannot map back
            continue

        # Convert gs://bucket/path/... to prefix for listing
        prefix = output_uri
        if prefix.startswith(f"gs://{bucket_name}/"):
            prefix = prefix.replace(f"gs://{bucket_name}/", "")
        # Ensure no leading slash
        prefix = prefix.lstrip("/")

        blobs = list(output_bucket.list_blobs(prefix=prefix))
        for blob in blobs:
            if not blob.name.endswith(".json"):
                continue
            json_content = blob.download_as_text()
            document = documentai.Document.from_json(json_content)

            record = {"application_id": app_id}
            text = document.text or ""

            email_match = re.search(
                r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text
            )
            record["email"] = email_match.group() if email_match else None

            phone_match = re.search(
                r"\b\d{3}[-.]?\d{3}[-.]?\d{4}(?:x\d+)?\b", text
            )
            record["phone"] = phone_match.group() if phone_match else None

            investment_total, loan_total = 0.0, 0.0
            for line in text.splitlines():
                if "Investment" in line:
                    amount_match = re.search(r"\$(-?\d+\.\d+)", line)
                    if amount_match:
                        try:
                            investment_total += float(amount_match.group(1))
                        except Exception:
                            pass
                elif "Loan Payment" in line:
                    amount_match = re.search(r"\$(-?\d+\.\d+)", line)
                    if amount_match:
                        try:
                            loan_total += float(amount_match.group(1))
                        except Exception:
                            pass

            record["investment_total"] = investment_total
            record["loan_total"] = loan_total
            record["doc_text"] = text
            results.append(record)

    return pd.DataFrame(results)

from google.cloud import documentai_v1beta3 as documentai

def create_identity_document_processor(project_id: str,  display_name: str ,processor_type,location: str = "us"):
    """
    Creates an Identity Document Proofing processor in Document AI.

    Args:
        project_id (str): GCP Project ID
        location (str): Processor location, e.g., "us"
        display_name (str): Name for the processor

    Returns:
        processor_id (str): The ID of the created processor
    """

    client = documentai.DocumentProcessorServiceClient()

    parent = f"projects/{project_id}/locations/us"

    # Identity Document Proofing processor type
    #processor_type = "ID_PROOFING_PROCESSOR"
    processor_type = processor_type

    processor = documentai.Processor(
        display_name=display_name,
        type_=processor_type
    )

    response = client.create_processor(parent=parent, processor=processor)
    print(f"Processor created: {response.name}")

    # Extract processor ID from full name
    processor_id = response.name.split("/")[-1]
    return processor_id


def initialize_docai(
    project_id: str, bucket_name: str, processor_display_name: str, location: str = "us"
) -> Tuple[str, str, str]:
    """
    Top-level initializer: enables API, grants bucket roles, ensures processor exists.
    Returns (docai_service_account, compute_service_account, processor_id).
    """
    enable_docai_api(project_id)
    docai_sa, compute_sa = grant_bucket_access_for_compute_and_docai(
        project_id, bucket_name, location=location
    )
    processor_id = get_or_create_processor(project_id, location, processor_display_name)
    return docai_sa, compute_sa, processor_id
