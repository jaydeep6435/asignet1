"""Target ML pipeline stage definitions for Milestone 1 architectural readiness.

Actual ML modules (PyTorch, PyTorch Geometric, Graph Transformer, Contrastive Learning,
Few-Shot Classification, and SHAP) will be implemented in subsequent milestones.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PlannedStage:
    """Descriptor for an intended architecture stage."""

    order: int
    name: str
    status: str
    description: str


PLANNED_ARCHITECTURE_STAGES: tuple[PlannedStage, ...] = (
    PlannedStage(
        order=1,
        name="Network Traffic Collection",
        status="not_implemented",
        description="Ingest raw network flows and packet captures for inspection.",
    ),
    PlannedStage(
        order=2,
        name="Data Preprocessing",
        status="not_implemented",
        description="Clean, normalize, and encode flow-level features for downstream modeling.",
    ),
    PlannedStage(
        order=3,
        name="Self-Supervised Learning",
        status="not_implemented",
        description="Learn representations from unlabeled traffic without prior attack signatures.",
    ),
    PlannedStage(
        order=4,
        name="Graph Construction",
        status="not_implemented",
        description="Represent network hosts, flows, and relationships as structured traffic graphs.",
    ),
    PlannedStage(
        order=5,
        name="Graph Transformer",
        status="not_implemented",
        description="Encode topological and temporal traffic patterns with attention over graphs.",
    ),
    PlannedStage(
        order=6,
        name="Contrastive Learning",
        status="not_implemented",
        description="Separate normal and anomalous embeddings in latent representation space.",
    ),
    PlannedStage(
        order=7,
        name="Few-Shot Classification",
        status="not_implemented",
        description="Adapt rapidly to emerging attack classes using minimal labeled examples.",
    ),
    PlannedStage(
        order=8,
        name="Known and Unknown Attack Detection",
        status="not_implemented",
        description="Classify known intrusion families and flag novel zero-day anomalies.",
    ),
    PlannedStage(
        order=9,
        name="SHAP Explainability",
        status="not_implemented",
        description="Provide feature-level attribution explaining detection decisions.",
    ),
    PlannedStage(
        order=10,
        name="Monitoring Dashboard and Alerts",
        status="not_implemented",
        description="Surface real-time telemetry, inspection views, and security alerts in the SOC UI.",
    ),
)
