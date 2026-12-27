"""High-level cost-aware, uncertainty-calibrated agent decision modeling subpackage.

Extends routerkit's Phase 1 two-model static routing core to multi-step,
multi-model + multi-tool agent scheduling (CostBench, tau2-bench, and generic
agent environments) without modifying any Phase 1 modules.
"""

from .types import (
    Action,
    AgentState,
    EpisodeRecord,
    ModelSpec,
    StepRecord,
    ToolSpec,
)
from .cost_model import CostBreakdown, UnifiedCostEstimator
from .uncertainty import (
    BetaBinomialToolTracker,
    PolicyAwareCalibrator,
    compute_rolling_etd,
    compute_tc_ece,
    semantic_token_logprob_uq,
)
from .risk_control import EpisodeGuaranteeResult, certify_episode_policy, episode_loss_ucb
from .decision_model import (
    AlwaysCheapBaseline,
    AlwaysFrontierBaseline,
    BaseDecisionModel,
    CostUnawareBaseline,
    DMLite,
    DecisionOutput,
    GraphFreeToolRegretModel,
    GreedyToolBaseline,
    SkillOrchestraBaseline,
    extract_graph_free_tool_features,
)
from .costbench_adapter import (
    CostBenchEpisodeRunner,
    CostBenchTaskInstance,
    MockModelBackend,
    load_costbench_queries,
)
from .openai_backend import (
    EndpointConfig,
    OpenAICompatibleBackend,
    build_semantic_mask,
)

__all__ = [
    "Action",
    "AgentState",
    "AlwaysCheapBaseline",
    "AlwaysFrontierBaseline",
    "BaseDecisionModel",
    "BetaBinomialToolTracker",
    "CostBenchEpisodeRunner",
    "CostBenchTaskInstance",
    "CostBreakdown",
    "CostUnawareBaseline",
    "DMLite",
    "DecisionOutput",
    "EndpointConfig",
    "EpisodeGuaranteeResult",
    "EpisodeRecord",
    "GraphFreeToolRegretModel",
    "GreedyToolBaseline",
    "MockModelBackend",
    "ModelSpec",
    "OpenAICompatibleBackend",
    "PolicyAwareCalibrator",
    "SkillOrchestraBaseline",
    "StepRecord",
    "ToolSpec",
    "UnifiedCostEstimator",
    "build_semantic_mask",
    "certify_episode_policy",
    "compute_rolling_etd",
    "compute_tc_ece",
    "episode_loss_ucb",
    "extract_graph_free_tool_features",
    "load_costbench_queries",
    "semantic_token_logprob_uq",
]
