
from __future__ import annotations

import threading
from unittest.mock import patch

import numpy as np
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.prototype_classifier import PrototypeBank, PrototypePredictionResult
from app.ml.zero_day_detector import NormalLabelConfig, predict_stage_a
from app.services.model_lifecycle_service import ModelLifecycleManager


def test_inference_slot_acquisition_rejection_and_release_on_success_and_error() -> None:
    manager = ModelLifecycleManager()

    with manager.acquire_inference_slot(1):
        assert manager._active_inferences == 1
        with pytest.raises(AppException) as exc_info, manager.acquire_inference_slot(1):
            pass
        assert exc_info.value.status_code == 503
        assert exc_info.value.error_code == "INFERENCE_CAPACITY_EXHAUSTED"
        assert manager._active_inferences == 1

    assert manager._active_inferences == 0

    with pytest.raises(RuntimeError, match="simulated inference failure"), manager.acquire_inference_slot(1):
        assert manager._active_inferences == 1
        raise RuntimeError("simulated inference failure")
    assert manager._active_inferences == 0

    with manager.acquire_inference_slot(1):
        assert manager._active_inferences == 1
    assert manager._active_inferences == 0

def test_inference_slot_concurrent_threads_no_deadlock_or_leak() -> None:
    manager = ModelLifecycleManager()
    entered = threading.Event()
    release = threading.Event()
    results: list[str] = []

    def worker_hold() -> None:
        with manager.acquire_inference_slot(1):
            entered.set()
            assert release.wait(timeout=5.0)
            results.append("acquired_first")

    t1 = threading.Thread(target=worker_hold)
    t1.start()
    assert entered.wait(timeout=5.0)

    try:
        with pytest.raises(AppException) as exc_info, manager.acquire_inference_slot(1):
            pass
        assert exc_info.value.error_code == "INFERENCE_CAPACITY_EXHAUSTED"
    finally:
        release.set()
        t1.join(timeout=5.0)

    assert results == ["acquired_first"]
    assert manager._active_inferences == 0

    with manager.acquire_inference_slot(1):
        assert manager._active_inferences == 1
    assert manager._active_inferences == 0

def test_stage_a_exact_threshold_equality_boundary() -> None:
    tau = 0.75
    bank = PrototypeBank(
        class_names=("BENIGN", "Web Attack - Brute Force"),
        prototypes=torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        support_counts=(10, 10),
        known_classes=("BENIGN", "Web Attack - Brute Force"),
        novel_classes=(),
        embedding_dim=4,
    )
    query_embeddings = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    controlled_proto_result = PrototypePredictionResult(
        predicted_classes=("Web Attack - Brute Force", "Web Attack - Brute Force", "BENIGN"),
        max_similarities=np.array([tau - 1e-6, tau, tau + 1e-6], dtype=np.float64),
        similarity_matrix=np.array(
            [
                [0.10, tau - 1e-6],
                [0.10, tau],
                [tau + 1e-6, 0.10],
            ],
            dtype=np.float64,
        ),
        class_names=bank.class_names,
        flow_ids=np.array([101, 102, 103], dtype=np.int64),
    )

    with patch(
        "app.ml.zero_day_detector.classify_with_prototypes",
        return_value=controlled_proto_result,
    ):
        batch = predict_stage_a(
            bank,
            query_embeddings,
            threshold=tau,
            normal_label_config=NormalLabelConfig(normal_labels=("BENIGN",)),
        )

    assert len(batch.predictions) == 3

    below, equal, above = batch.predictions
    assert below.max_similarity < tau
    assert below.category == "UNKNOWN"
    assert below.predicted_class is None

    assert equal.max_similarity == tau
    assert equal.category == "KNOWN_ATTACK"
    assert equal.predicted_class == "Web Attack - Brute Force"

    assert above.max_similarity > tau
    assert above.category == "NORMAL"
    assert above.predicted_class == "BENIGN"
