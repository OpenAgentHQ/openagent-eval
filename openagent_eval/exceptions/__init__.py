"""Custom exception hierarchy for OpenAgent Eval.

All exceptions inherit from OpenAgentEvalError for consistent error handling.
"""

from openagent_eval.exceptions.base import OpenAgentEvalError
from openagent_eval.exceptions.benchmark import (
    BenchmarkError,
    BenchmarkPayloadError,
    BenchmarkSubmissionError,
)
from openagent_eval.exceptions.cache import CacheError
from openagent_eval.exceptions.cli import CLIError, CommandError, ValidationError
from openagent_eval.exceptions.config import ConfigurationError
from openagent_eval.exceptions.corpus import (
    CorpusAuditError,
    CorpusError,
    CorpusNotFoundError,
    CorpusValidationError,
)
from openagent_eval.exceptions.dataset import (
    DatasetError,
    DatasetNotFoundError,
    DatasetValidationError,
    InvalidDatasetError,
)
from openagent_eval.exceptions.diagnosis import (
    BlameAttributionError,
    DiagnosisError,
    DiagnosisExecutionError,
)
from openagent_eval.exceptions.mcp import MCPError, MCPRequestError, RunRefusedError
from openagent_eval.exceptions.metric import (
    MetricError,
    MetricExecutionError,
    MetricNotFoundError,
    MetricTimeoutError,
)
from openagent_eval.exceptions.plugin import (
    PluginError,
    PluginLoadError,
    PluginNotFoundError,
    PluginValidationError,
)
from openagent_eval.exceptions.provider import (
    ProviderConnectionError,
    ProviderError,
    ProviderExecutionError,
    ProviderNotFoundError,
)
from openagent_eval.exceptions.report import ReportNotFoundError
from openagent_eval.exceptions.synthesis import SynthesisError, SynthesisExecutionError

__all__ = [
    "OpenAgentEvalError",
    "BenchmarkError",
    "BenchmarkPayloadError",
    "BenchmarkSubmissionError",
    "CacheError",
    "ConfigurationError",
    "CorpusAuditError",
    "CorpusError",
    "CorpusNotFoundError",
    "CorpusValidationError",
    "DatasetError",
    "DatasetNotFoundError",
    "InvalidDatasetError",
    "DatasetValidationError",
    "MetricError",
    "MetricNotFoundError",
    "MetricExecutionError",
    "MetricTimeoutError",
    "ProviderError",
    "ProviderNotFoundError",
    "ProviderConnectionError",
    "ProviderExecutionError",
    "PluginError",
    "PluginNotFoundError",
    "PluginValidationError",
    "PluginLoadError",
    "CLIError",
    "CommandError",
    "ValidationError",
    "DiagnosisError",
    "DiagnosisExecutionError",
    "BlameAttributionError",
    "SynthesisError",
    "SynthesisExecutionError",
    "MCPError",
    "MCPRequestError",
    "RunRefusedError",
    "ReportNotFoundError",
]
