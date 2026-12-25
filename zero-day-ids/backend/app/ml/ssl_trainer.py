
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from fastapi import status
from pydantic import BaseModel, Field

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.contrastive_loss import MIN_TEMPERATURE, EdgeContrastiveLoss
from app.ml.experiment_registry import (
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
    set_global_seed,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.pair_builder import build_edge_contrastive_pairs
from app.ml.pyg_adapter import PyGGraphBundle


class SSLTrainingConfig(BaseModel):

    epochs: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    temperature: float = Field(default=0.2, ge=MIN_TEMPERATURE)
    use_scheduler: bool = Field(default=True)
    early_stopping_patience: int = Field(default=5, ge=1)
    early_stopping_min_delta: float = Field(default=1e-4, ge=0.0)
    max_negatives: int | None = Field(default=None, ge=1)

@dataclass(frozen=True)
class SSLTrainingResult:

    experiment_id: str
    completed_epochs: int
    global_step: int
    best_metric: float | None
    stopped_early: bool
    history: list[dict[str, Any]]
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path | None

class SelfSupervisedTrainer:

    def __init__(
        self,
        *,
        experiment_config: ExperimentConfig,
        model_config: GraphTransformerConfig,
        training_config: SSLTrainingConfig,
        feature_schema: FeatureSchemaMetadata,
        registry: ExperimentRegistry | None = None,
        checkpoint_manager: CheckpointManager | None = None,
    ) -> None:
        if (
            len(feature_schema.node_feature_names) != model_config.node_dim
            or len(feature_schema.edge_feature_names) != model_config.edge_dim
        ):
            raise AppException(
                message="model_config node_dim/edge_dim must match feature_schema dimensions.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MODEL_SCHEMA_MISMATCH",
            )

        self.experiment_config = experiment_config
        self.model_config = model_config
        self.training_config = training_config
        self.feature_schema = feature_schema
        self.registry = registry or ExperimentRegistry()
        self.checkpoint_manager = checkpoint_manager or CheckpointManager()
        self.device = torch.device(experiment_config.device)

        set_global_seed(experiment_config.seed)

        self.encoder = GraphTransformerEncoder(model_config).to(self.device)
        self.criterion = EdgeContrastiveLoss(temperature=training_config.temperature)
        self.optimizer = torch.optim.AdamW(
            self.encoder.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        self.scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=training_config.epochs,
            )
            if training_config.use_scheduler
            else None
        )

    def _compatibility_spec(self, experiment_id: str) -> CheckpointCompatibilitySpec:
        return CheckpointCompatibilitySpec(
            node_feature_names=tuple(self.feature_schema.node_feature_names),
            edge_feature_names=tuple(self.feature_schema.edge_feature_names),
            zero_day_protocol=self.experiment_config.zero_day_protocol,
            withheld_attack_classes=tuple(self.experiment_config.withheld_attack_classes),
            experiment_id=experiment_id,
        )

    def _run_validation_step(self, val_bundle: PyGGraphBundle) -> dict[str, Any]:
        self.encoder.eval()
        val_seed_1 = self.experiment_config.seed + 900_001
        val_seed_2 = self.experiment_config.seed + 900_002
        val_neg_seed = self.experiment_config.seed + 900_003

        val_batch = build_edge_contrastive_pairs(
            val_bundle,
            self.experiment_config.augmentation,
            seed_view_1=val_seed_1,
            seed_view_2=val_seed_2,
            max_negatives=self.training_config.max_negatives,
            negative_seed=val_neg_seed,
        )

        with torch.no_grad():
            out_1 = self.encoder(val_batch.view_1.to(self.device), return_projection=True)
            out_2 = self.encoder(val_batch.view_2.to(self.device), return_projection=True)
            assert out_1.projected_embeddings is not None
            assert out_2.projected_embeddings is not None
            val_res = self.criterion(out_1.projected_embeddings, out_2.projected_embeddings, val_batch)

        return {
            "val_loss": float(val_res.loss.item()) if val_res.loss is not None else None,
            "val_skipped": val_res.skipped,
            "val_skip_reason": val_res.skip_reason,
            "val_positive_pairs": val_res.num_positive_pairs,
        }

    def fit(
        self,
        pretrain_bundle: PyGGraphBundle,
        *,
        val_bundle: PyGGraphBundle | None = None,
        experiment_id: str | None = None,
        resume_from_filename: str | None = None,
    ) -> SSLTrainingResult:
        if (
            pretrain_bundle.node_feature_names != tuple(self.feature_schema.node_feature_names)
            or pretrain_bundle.edge_feature_names != tuple(self.feature_schema.edge_feature_names)
        ):
            raise AppException(
                message="pretrain_bundle feature names do not match feature_schema.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_GRAPH_FEATURES",
            )

        if val_bundle is not None and (
            val_bundle.node_feature_names != tuple(self.feature_schema.node_feature_names)
            or val_bundle.edge_feature_names != tuple(self.feature_schema.edge_feature_names)
        ):
            raise AppException(
                message="val_bundle feature names do not match feature_schema.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_GRAPH_FEATURES",
            )

        pretrain_edge_count = int(pretrain_bundle.data.edge_index.shape[1])

        if resume_from_filename is not None:
            if experiment_id is None:
                raise AppException(
                    message="experiment_id is required when resuming from a checkpoint.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="EXPERIMENT_ID_REQUIRED",
                )
            exp_id = experiment_id
            payload = self.checkpoint_manager.load_checkpoint(
                experiment_id=exp_id,
                filename=resume_from_filename,
                compatibility=self._compatibility_spec(exp_id),
                restore_rng=True,
            )
            self.encoder.load_state_dict(payload["model_state_dict"])
            if payload.get("optimizer_state_dict") is not None:
                self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            if self.scheduler is not None and payload.get("scheduler_state_dict") is not None:
                self.scheduler.load_state_dict(payload["scheduler_state_dict"])
            start_epoch = int(payload["epoch"]) + 1
            global_step = int(payload["global_step"])
            ckpt_metrics = payload.get("metrics") or {}
            best_metric: float | None = ckpt_metrics.get("best_metric")
            epochs_without_improvement = int(ckpt_metrics.get("epochs_without_improvement", 0))
        else:
            exp_id = self.registry.create_experiment(
                self.experiment_config,
                feature_schema=self.feature_schema,
                split_counts={
                    "pretrain_edges": pretrain_edge_count,
                    "val_edges": int(val_bundle.data.edge_index.shape[1]) if val_bundle is not None else 0,
                },
                experiment_id=experiment_id,
            )
            start_epoch = 0
            global_step = 0
            best_metric = None
            epochs_without_improvement = 0

        self.registry.update_status(exp_id, "running")
        history: list[dict[str, Any]] = []
        stopped_early = False
        best_ckpt_path: Path | None = None
        last_ckpt_path: Path | None = None

        try:
            for epoch in range(start_epoch, self.training_config.epochs):
                self.encoder.train()
                seed_v1 = self.experiment_config.seed + (epoch * 2) + 1
                seed_v2 = self.experiment_config.seed + (epoch * 2) + 2
                neg_seed = self.experiment_config.seed + (epoch * 2) + 100_003

                batch = build_edge_contrastive_pairs(
                    pretrain_bundle,
                    self.experiment_config.augmentation,
                    seed_view_1=seed_v1,
                    seed_view_2=seed_v2,
                    max_negatives=self.training_config.max_negatives,
                    negative_seed=neg_seed,
                )

                self.optimizer.zero_grad(set_to_none=True)
                out_1 = self.encoder(batch.view_1.to(self.device), return_projection=True)
                out_2 = self.encoder(batch.view_2.to(self.device), return_projection=True)
                assert out_1.projected_embeddings is not None
                assert out_2.projected_embeddings is not None

                loss_res = self.criterion(
                    out_1.projected_embeddings,
                    out_2.projected_embeddings,
                    batch,
                )

                if not loss_res.skipped and loss_res.loss is not None:
                    loss_res.loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.encoder.parameters(),
                        self.training_config.grad_clip_norm,
                    )
                    self.optimizer.step()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    global_step += 1
                    train_loss_val: float | None = float(loss_res.loss.item())
                else:
                    train_loss_val = None

                epoch_metrics: dict[str, Any] = {
                    "epoch": epoch,
                    "train_loss": train_loss_val,
                    "train_skipped": loss_res.skipped,
                    "train_skip_reason": loss_res.skip_reason or "",
                    "positive_pairs": loss_res.num_positive_pairs,
                    "negatives_per_anchor": loss_res.num_negatives_per_anchor,
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                }

                if val_bundle is not None:
                    val_metrics = self._run_validation_step(val_bundle)
                    epoch_metrics.update(val_metrics)
                    monitored = val_metrics["val_loss"]
                else:
                    monitored = None

                improved = False
                if monitored is not None:
                    if best_metric is None or (best_metric - monitored) > self.training_config.early_stopping_min_delta:
                        best_metric = monitored
                        epochs_without_improvement = 0
                        improved = True
                    else:
                        epochs_without_improvement += 1

                epoch_metrics["best_metric"] = best_metric
                epoch_metrics["epochs_without_improvement"] = epochs_without_improvement

                loggable = {k: v for k, v in epoch_metrics.items() if v is not None}
                self.registry.log_metrics(exp_id, step=global_step, epoch=epoch, metrics=loggable)
                history.append(epoch_metrics)

                ckpt_payload_metrics = {
                    "train_loss": train_loss_val,
                    "val_loss": epoch_metrics.get("val_loss"),
                    "best_metric": best_metric,
                    "epochs_without_improvement": epochs_without_improvement,
                }
                if improved:
                    best_ckpt_path = self.checkpoint_manager.save_checkpoint(
                        experiment_id=exp_id,
                        filename="best.pt",
                        config=self.experiment_config,
                        feature_schema=self.feature_schema,
                        epoch=epoch,
                        global_step=global_step,
                        model_state_dict=self.encoder.state_dict(),
                        optimizer_state_dict=self.optimizer.state_dict(),
                        scheduler_state_dict=self.scheduler.state_dict() if self.scheduler is not None else None,
                        pretrain_edge_count=pretrain_edge_count,
                        metrics=ckpt_payload_metrics,
                    )

                last_ckpt_path = self.checkpoint_manager.save_checkpoint(
                    experiment_id=exp_id,
                    filename="last.pt",
                    config=self.experiment_config,
                    feature_schema=self.feature_schema,
                    epoch=epoch,
                    global_step=global_step,
                    model_state_dict=self.encoder.state_dict(),
                    optimizer_state_dict=self.optimizer.state_dict(),
                    scheduler_state_dict=self.scheduler.state_dict() if self.scheduler is not None else None,
                    pretrain_edge_count=pretrain_edge_count,
                    metrics=ckpt_payload_metrics,
                )

                if val_bundle is not None and epochs_without_improvement >= self.training_config.early_stopping_patience:
                    stopped_early = True
                    break

            self.registry.update_status(
                exp_id,
                "completed",
                metadata={
                    "completed_epochs": len(history),
                    "global_step": global_step,
                    "best_metric": best_metric,
                    "stopped_early": stopped_early,
                },
            )
        except Exception as exc:
            self.registry.update_status(exp_id, "failed", error_message=str(exc))
            raise

        return SSLTrainingResult(
            experiment_id=exp_id,
            completed_epochs=len(history),
            global_step=global_step,
            best_metric=best_metric,
            stopped_early=stopped_early,
            history=history,
            best_checkpoint_path=best_ckpt_path,
            last_checkpoint_path=last_ckpt_path,
        )
