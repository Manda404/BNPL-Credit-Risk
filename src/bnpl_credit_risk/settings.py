"""Environment settings and typed configuration loading.

Two layers are kept deliberately separate:

- `Settings` (pydantic-settings): typed defaults for paths, log level and random
  seed, with optional overrides from `.env` / real environment variables.
- `*Config` models below: read from `configs/*.yaml`. Pipeline-specific,
  versioned in git, meant to be reviewed like code.

Both resolve paths relative to `project_root()`, never absolute paths baked
into source.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from bnpl_credit_risk.constants import (
    RISK_SCOPES,
    THRESHOLD_POLICIES,
    VALIDATION_STRATEGIES,
)
from bnpl_credit_risk.exceptions import ConfigError


@lru_cache(maxsize=1)
def project_root() -> Path:
    """Locate the project root by walking up from this file to find pyproject.toml."""
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    raise ConfigError("Could not locate project root (no pyproject.toml found above settings.py)")


class Settings(BaseSettings):
    """Central defaults; optionally override via `.env` or BNPL_* environment variables.

    No environment file is required to use these settings.
    """

    model_config = SettingsConfigDict(
        env_prefix="BNPL_", env_file=project_root() / ".env", extra="ignore"
    )

    data_raw_path: str = "data/raw/BNPL_CreditRisk_Dataset.csv"
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"
    log_level: str = "INFO"
    random_seed: int = 42
    # Operational database (docker-compose.db.yml). Passwords come from .env.
    database_url: str = "postgresql+psycopg://bnpl_owner@127.0.0.1:55433/bnpl"
    database_readonly_url: str = "postgresql+psycopg://agent_readonly@127.0.0.1:55433/bnpl"
    # Agents (Claude API). Unset: the SDK uses the `ant auth login` profile instead.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    # Chat app (app/): one `name:password-hash` line per user, written by `make app-user`.
    app_users_file: str = ".app_users"

    def resolve(self, relative_path: str) -> Path:
        path = Path(relative_path)
        return path if path.is_absolute() else project_root() / path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# --------------------------------------------------------------------------- #
# configs/base.yaml
# --------------------------------------------------------------------------- #
class BaseConfig(BaseModel):
    project_name: str
    random_seed: int


# --------------------------------------------------------------------------- #
# configs/data.yaml
# --------------------------------------------------------------------------- #
class ValidationPolicyConfig(BaseModel):
    strategy: Literal["strict", "warn", "quarantine"]
    quarantine_output_dir: str


class BoundConfig(BaseModel):
    min: float
    max: float


class DataQualityVisualizationConfig(BaseModel):
    size: tuple[float, float]

    @field_validator("size")
    @classmethod
    def validate_size(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(dimension <= 0 for dimension in value):
            raise ValueError("data quality visualization dimensions must be strictly positive")
        return value


class DataQualityConfig(BaseModel):
    visualization: DataQualityVisualizationConfig


class ExploratoryAnalysisConfig(BaseModel):
    visualization: DataQualityVisualizationConfig


class DriftConfig(BaseModel):
    warning_psi: float = Field(gt=0)
    critical_psi: float = Field(gt=0)
    recent_fraction: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def validate_threshold_order(self) -> DriftConfig:
        if self.critical_psi <= self.warning_psi:
            raise ValueError("critical_psi must be greater than warning_psi")
        return self


class MonitoringConfig(BaseModel):
    """Alert thresholds of the monitoring report: an alert asks for a review, never
    retrains the model."""

    min_cohort_size: int = Field(ge=1)
    min_roc_auc: float = Field(gt=0.5, lt=1)
    max_ece: float = Field(gt=0, lt=1)
    max_loss_gap: float = Field(gt=0)  # |realized / predicted credit loss - 1|


class DataConfig(BaseModel):
    validation: ValidationPolicyConfig
    quality_report: DataQualityConfig
    exploratory_analysis: ExploratoryAnalysisConfig
    drift: DriftConfig
    monitoring: MonitoringConfig
    id_column: str
    target_column: str
    date_column: str
    required_columns: list[str]
    numeric_columns: list[str]
    categorical_columns: list[str]
    bounds: dict[str, BoundConfig]
    allowed_values: dict[str, list[str]]


# --------------------------------------------------------------------------- #
# configs/features.yaml
# --------------------------------------------------------------------------- #
class EngineeredFeatureConfig(BaseModel):
    enabled: bool
    requires: list[str]
    leaky: bool
    bins: list[float] | None = None
    labels: list[str] | None = None
    mapping: dict[int, str] | None = None
    risk_score_threshold: float | None = None


class DatasetOutputConfig(BaseModel):
    directory: str
    train_filename: str
    test_filename: str


class FeaturesConfig(BaseModel):
    engineered_features: dict[str, EngineeredFeatureConfig]
    leaky_raw_columns: dict[str, str]
    leakage_output: DatasetOutputConfig
    feature_output: DatasetOutputConfig
    numeric_features: list[str]
    categorical_features: list[str]
    behavioral_numeric_features: list[str]
    behavioral_categorical_features: list[str]
    # Written by notebook 04, read by the boosting trainers of notebook 05.
    selected_features_file: str = "configs/selected_features.yaml"


# --------------------------------------------------------------------------- #
# configs/model.yaml
# --------------------------------------------------------------------------- #
class CrossValidationConfig(BaseModel):
    enabled: bool
    n_splits: int
    shuffle: bool
    early_stopping_rounds: int = Field(gt=0)


class BenchmarkVisualizationConfig(BaseModel):
    size: tuple[float, float]
    top_n_features: int = Field(gt=0)
    shap_sample_size: int = Field(gt=0)
    shap_top_n: int = Field(gt=0)

    @field_validator("size")
    @classmethod
    def validate_size(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(dimension <= 0 for dimension in value):
            raise ValueError("benchmark visualization dimensions must be strictly positive")
        return value


class BoostingBenchmarkConfig(BaseModel):
    models: list[Literal["XGBoost", "LightGBM", "CatBoost"]]
    selection_metric: Literal["ROC-AUC", "PR-AUC", "MCC"]
    comparison_threshold: float = Field(ge=0, le=1)
    artifact_subdirectory: str
    threshold_grid_start: float = Field(ge=0, lt=1)
    threshold_grid_stop: float = Field(gt=0, le=1)
    threshold_grid_step: float = Field(gt=0, lt=1)
    lightgbm_params: dict[str, Any]
    catboost_params: dict[str, Any]
    visualization: BenchmarkVisualizationConfig

    @model_validator(mode="after")
    def validate_threshold_grid(self) -> BoostingBenchmarkConfig:
        if self.threshold_grid_stop <= self.threshold_grid_start:
            raise ValueError("threshold_grid_stop must be greater than threshold_grid_start")
        if not self.models:
            raise ValueError("at least one boosting model must be configured")
        if len(self.models) != len(set(self.models)):
            raise ValueError("boosting benchmark model names must be unique")
        return self


class ModelConfig(BaseModel):
    risk_scope: Literal["application_risk", "behavioral_risk"]
    xgboost_params: dict[str, Any]
    cross_validation: CrossValidationConfig
    benchmark: BoostingBenchmarkConfig


# --------------------------------------------------------------------------- #
# configs/training.yaml
# --------------------------------------------------------------------------- #
class SplitConfig(BaseModel):
    strategy: Literal["stratified_random", "group_by_user", "time_based"]
    test_size: float
    random_seed: int


class MLflowUIConfig(BaseModel):
    host: str
    port: int = Field(gt=0, le=65535)
    workers: int = Field(default=1, ge=1)
    startup_timeout_seconds: int = Field(default=15, gt=0)


class MLflowRunConfig(BaseModel):
    enabled: bool
    directory: str = "mlruns"  # relative to the project root
    experiment_name: str
    registered_model_name: str
    champion_alias: str
    log_system_metrics: bool = True
    log_dataset_artifacts: bool = True
    log_model: bool = True
    ui: MLflowUIConfig

    @property
    def path(self) -> Path:
        """Project-local MLflow store, the same whatever the working directory."""
        directory = Path(self.directory)
        return directory if directory.is_absolute() else project_root() / directory

    @property
    def remote_uri(self) -> str | None:
        """Explicit opt-in to a central server (e.g. Databricks) via MLFLOW_TRACKING_URI."""
        return os.environ.get("MLFLOW_TRACKING_URI") or None

    @property
    def tracking_uri(self) -> str:
        return self.remote_uri or f"sqlite:///{self.path / 'mlflow.db'}"

    @property
    def artifact_uri(self) -> str | None:
        # A remote server chooses its own artifact store.
        return None if self.remote_uri else (self.path / "artifacts").as_uri()


class CostMatrixConfig(BaseModel):
    false_negative_cost: float
    false_positive_cost: float


class ThresholdPolicyConfig(BaseModel):
    policy: Literal["fixed", "best_f1", "min_recall", "min_precision", "cost_matrix"]
    fixed_value: float
    min_recall: float
    min_precision: float
    cost_matrix: CostMatrixConfig


class RiskBandConfig(BaseModel):
    name: str
    max_probability: float


class TrainingConfig(BaseModel):
    mlflow: MLflowRunConfig
    threshold: ThresholdPolicyConfig
    risk_bands: list[RiskBandConfig]


# --------------------------------------------------------------------------- #
# configs/data_split.yaml
# --------------------------------------------------------------------------- #
class DataSplitOutputConfig(BaseModel):
    directory: str
    train_filename: str
    test_filename: str


class DataSplitVisualizationConfig(BaseModel):
    size: tuple[float, float]
    path: str

    @field_validator("size")
    @classmethod
    def validate_size(cls, value: tuple[float, float]) -> tuple[float, float]:
        if any(dimension <= 0 for dimension in value):
            raise ValueError("visualization size dimensions must be strictly positive")
        return value


class StratifiedDataSplitConfig(BaseModel):
    strategy: Literal["stratified_random", "group_by_user", "time_based"] = "stratified_random"
    test_size: float = Field(gt=0, lt=1)
    random_seed: int
    output: DataSplitOutputConfig
    visualization: DataSplitVisualizationConfig


# --------------------------------------------------------------------------- #
# configs/inference.yaml
# --------------------------------------------------------------------------- #
class OutputConfig(BaseModel):
    format: str
    directory: str
    filename: str
    columns: list[str]


class InferenceConfig(BaseModel):
    model_version: str
    require_approved_model: bool
    input_path: str
    validation: ValidationPolicyConfig
    output: OutputConfig
    submission_columns: list[str]
    visualization: DataQualityVisualizationConfig


# --------------------------------------------------------------------------- #
# configs/business.yaml
# --------------------------------------------------------------------------- #
class BusinessConfig(BaseModel):
    currency: str
    merchant_fee_rate: float = Field(ge=0)
    customer_apr: float = Field(ge=0)
    interest_free_installments: int = Field(ge=1)
    cost_of_funds_apr: float = Field(ge=0)
    loss_given_default: float = Field(ge=0, le=1)
    operating_cost_per_loan: float = Field(ge=0)
    model_annual_cost: float = Field(ge=0)
    bootstrap_samples: int = Field(gt=0)


# --------------------------------------------------------------------------- #
# configs/logging.yaml
# --------------------------------------------------------------------------- #
class ConsoleSinkConfig(BaseModel):
    enabled: bool
    colorize: bool


class FileSinkConfig(BaseModel):
    enabled: bool
    path: str
    rotation: str
    retention: str
    compression: str


class LoggingConfig(BaseModel):
    level: str
    console: ConsoleSinkConfig
    file: FileSinkConfig


# --------------------------------------------------------------------------- #
# Aggregate + loader
# --------------------------------------------------------------------------- #
class ProjectConfig(BaseModel):
    base: BaseConfig
    data: DataConfig
    features: FeaturesConfig
    model: ModelConfig
    training: TrainingConfig
    data_split: StratifiedDataSplitConfig
    inference: InferenceConfig
    logging: LoggingConfig
    business: BusinessConfig

    model_config = {"protected_namespaces": ()}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if not isinstance(content, dict):
        raise ConfigError(f"Config file {path} did not parse to a mapping")
    return content


def load_config(config_dir: Path | None = None) -> ProjectConfig:
    """Load and validate the full project configuration from `config_dir`
    (default `<project_root>/configs`)."""
    config_dir = config_dir or (project_root() / "configs")

    base = BaseConfig.model_validate(_load_yaml(config_dir / "base.yaml"))
    data = DataConfig.model_validate(_load_yaml(config_dir / "data.yaml"))
    features = FeaturesConfig.model_validate(_load_yaml(config_dir / "features.yaml"))
    model = ModelConfig.model_validate(_load_yaml(config_dir / "model.yaml"))
    training = TrainingConfig.model_validate(_load_yaml(config_dir / "training.yaml"))
    data_split = StratifiedDataSplitConfig.model_validate(
        _load_yaml(config_dir / "data_split.yaml")
    )
    inference = InferenceConfig.model_validate(_load_yaml(config_dir / "inference.yaml"))
    logging_cfg = LoggingConfig.model_validate(_load_yaml(config_dir / "logging.yaml"))
    business = BusinessConfig.model_validate(_load_yaml(config_dir / "business.yaml"))

    if model.risk_scope not in RISK_SCOPES:
        raise ConfigError(f"Unknown risk_scope '{model.risk_scope}', expected one of {RISK_SCOPES}")
    if training.threshold.policy not in THRESHOLD_POLICIES:
        raise ConfigError(f"Unknown threshold policy '{training.threshold.policy}'")
    if data.validation.strategy not in VALIDATION_STRATEGIES:
        raise ConfigError(f"Unknown validation strategy '{data.validation.strategy}'")

    return ProjectConfig(
        base=base,
        data=data,
        features=features,
        model=model,
        training=training,
        data_split=data_split,
        inference=inference,
        logging=logging_cfg,
        business=business,
    )
