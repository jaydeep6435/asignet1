
from dataclasses import dataclass


@dataclass(frozen=True)
class PlannedStage:

    order: int
    name: str
    status: str
    description: str

PLANNED_ARCHITECTURE_STAGES: tuple[PlannedStage, ...] = (
    PlannedStage(
        order=1,
        name="Network Traffic Collection",
        status="implemented",
        description="Ingest raw CSV, PCAP, and PCAPNG network flows with SHA-256 deduplication and size validation.",
    ),
    PlannedStage(
        order=2,
        name="Data Preprocessing",
        status="implemented",
        description="Clean, normalize, and encode canonical 25-edge and 8-node flow features with strict label isolation.",
    ),
    PlannedStage(
        order=3,
        name="Self-Supervised Learning",
        status="implemented",
        description="Learn representations from unlabeled traffic without prior attack signatures.",
    ),
    PlannedStage(
        order=4,
        name="Graph Construction",
        status="implemented",
        description="Represent network hosts and flows as bounded or full directed traffic graphs with topology statistics.",
    ),
    PlannedStage(
        order=5,
        name="Graph Transformer",
        status="implemented",
        description="Encode topological and temporal traffic patterns with attention over host-flow graphs.",
    ),
    PlannedStage(
        order=6,
        name="Contrastive Learning",
        status="implemented",
        description="Separate normal and anomalous embeddings in latent representation space (M4.6.2 active baseline; M4.6.3 experimental).",
    ),
    PlannedStage(
        order=7,
        name="Few-Shot Classification",
        status="implemented",
        description="Prototype-based classification and few-shot adaptation for emerging attack classes.",
    ),
    PlannedStage(
        order=8,
        name="Known and Unknown Attack Detection",
        status="implemented",
        description="Classifies known attack patterns and identifies previously unseen traffic as unconfirmed anomaly candidates using similarity-based rejection.",
    ),
    PlannedStage(
        order=9,
        name="SHAP Explainability",
        status="implemented",
        description="Provide cached local and global SHAP feature-level attributions with subgraph parity checks.",
    ),
    PlannedStage(
        order=10,
        name="Monitoring Dashboard and Alerts",
        status="implemented",
        description="Surface detection telemetry, SHAP explanations, and auditable alert triage workflows in the SOC UI.",
    ),
)
