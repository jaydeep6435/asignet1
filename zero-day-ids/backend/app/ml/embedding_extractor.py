
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import status

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.graph_dataset import (
    GraphFeaturePreprocessor,
    LoadedGraphArtifacts,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.pyg_adapter import PyGGraphBundle, prepare_pyg_bundle


@dataclass(frozen=True)
class ExtractedEmbeddings:

    embeddings: torch.Tensor
    flow_ids: np.ndarray
    edge_traceability: pd.DataFrame
    metadata: dict[str, Any]

def load_frozen_encoder(
    *,
    checkpoint_manager: CheckpointManager,
    experiment_id: str,
    filename: str,
    model_config: GraphTransformerConfig,
    compatibility: CheckpointCompatibilitySpec | None = None,
    device: str = "cpu",
) -> tuple[GraphTransformerEncoder, dict[str, Any]]:
    payload = checkpoint_manager.load_checkpoint(
        experiment_id=experiment_id,
        filename=filename,
        compatibility=compatibility,
        restore_rng=False,
    )

    encoder = GraphTransformerEncoder(model_config).to(torch.device(device))
    try:
        encoder.load_state_dict(payload["model_state_dict"])
    except (RuntimeError, KeyError) as exc:
        raise AppException(
            message=f"Checkpoint model_state_dict is incompatible with GraphTransformerConfig: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_MODEL_STATE",
        ) from exc

    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    return encoder, payload

def extract_edge_embeddings(
    encoder: GraphTransformerEncoder,
    bundle: PyGGraphBundle,
    *,
    device: str = "cpu",
    checkpoint_metadata: dict[str, Any] | None = None,
) -> ExtractedEmbeddings:
    if "flow_id" not in bundle.edge_traceability.columns:
        raise AppException(
            message="edge_traceability is missing required 'flow_id' column.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_FLOW_TRACEABILITY",
        )

    num_edges = int(bundle.data.edge_index.shape[1]) if bundle.data.edge_index is not None else 0
    if len(bundle.edge_traceability) != num_edges:
        raise AppException(
            message="edge_traceability row count does not match PyG edge count.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="TRACEABILITY_COUNT_MISMATCH",
        )

    flow_series = bundle.edge_traceability["flow_id"]
    if flow_series.isna().any() or flow_series.nunique() != len(flow_series):
        raise AppException(
            message="edge_traceability flow_id values must be non-null and unique.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_FLOW_TRACEABILITY",
        )

    was_training = encoder.training
    encoder.eval()
    try:
        with torch.no_grad():
            output = encoder(bundle.data.to(torch.device(device)), return_projection=False)
    finally:
        if was_training:
            encoder.eval()

    embeddings = output.edge_embeddings.detach().cpu()
    expected_dim = encoder.config.embedding_dim

    if embeddings.ndim != 2 or int(embeddings.shape[0]) != num_edges or int(embeddings.shape[1]) != expected_dim:
        raise AppException(
            message=(
                f"Extracted edge_embeddings shape {tuple(embeddings.shape)} does not match "
                f"expected ({num_edges}, {expected_dim})."
            ),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVALID_EXTRACTED_EMBEDDINGS",
        )

    if not torch.isfinite(embeddings).all():
        raise AppException(
            message="Extracted edge_embeddings contain NaN or Inf values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NON_FINITE_EMBEDDINGS",
        )

    flow_ids = flow_series.astype(np.int64).to_numpy()
    meta: dict[str, Any] = {
        "num_edges": num_edges,
        "embedding_dim": expected_dim,
        "representation": "edge_embeddings",
        "return_projection": False,
        "node_feature_names": list(bundle.node_feature_names),
        "edge_feature_names": list(bundle.edge_feature_names),
    }
    if checkpoint_metadata:
        meta["checkpoint_experiment_id"] = checkpoint_metadata.get("experiment_id")
        meta["checkpoint_epoch"] = checkpoint_metadata.get("epoch")
        meta["checkpoint_global_step"] = checkpoint_metadata.get("global_step")

    return ExtractedEmbeddings(
        embeddings=embeddings.to(dtype=torch.float32),
        flow_ids=flow_ids,
        edge_traceability=bundle.edge_traceability.copy(deep=True),
        metadata=meta,
    )

def extract_partition_embeddings(
    *,
    partition_view: LoadedGraphArtifacts,
    preprocessor: GraphFeaturePreprocessor,
    encoder: GraphTransformerEncoder,
    device: str = "cpu",
    checkpoint_metadata: dict[str, Any] | None = None,
) -> ExtractedEmbeddings:
    prepared = transform_graph_features(partition_view, preprocessor)
    bundle = prepare_pyg_bundle(prepared)
    return extract_edge_embeddings(
        encoder,
        bundle,
        device=device,
        checkpoint_metadata=checkpoint_metadata,
    )
