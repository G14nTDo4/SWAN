"""Core standardized data structures shared across all pathology agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ROI:
    """Region of interest in level-0 pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    magnification: float
    patch_id: str = ""
    score: Optional[float] = None
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


@dataclass
class VQASample:
    """Standardized WSI-VQA / classification query."""

    sample_id: str
    slide_id: str
    slide_path: str
    question: str
    choices: List[str] = field(default_factory=list)
    ground_truth: str = ""
    question_type: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_mcq(self) -> bool:
        return len(self.choices) > 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StepRecord:
    """Single step in an agent's reasoning / exploration trajectory."""

    step: int
    stage: str
    action: str
    rois: List[ROI] = field(default_factory=list)
    query: str = ""
    observation: str = ""
    thought: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["rois"] = [r.to_dict() for r in self.rois]
        return d


@dataclass
class UsageStats:
    """Resource and efficiency accounting per sample."""

    vlm_calls: int = 0
    llm_calls: int = 0
    num_images: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_hits: int = 0
    vlm_latency_sec: float = 0.0
    wall_time_sec: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add_call(
        self,
        *,
        num_images: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_sec: float = 0.0,
        cached: bool = False,
    ) -> None:
        if num_images > 0:
            self.vlm_calls += 1
        else:
            self.llm_calls += 1
        self.num_images += int(num_images)
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.vlm_latency_sec += float(latency_sec)
        if cached:
            self.cached_hits += 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d


@dataclass
class AgentResult:
    """Standardized output returned by every registered pathology agent."""

    sample_id: str
    slide_id: str
    agent_name: str
    question: str
    choices: List[str]
    ground_truth: str
    pred_answer: str
    pred_choice_idx: Optional[int]
    is_correct: Optional[bool]
    explanation: str
    trajectory: List[StepRecord] = field(default_factory=list)
    visited_rois: List[ROI] = field(default_factory=list)
    usage: UsageStats = field(default_factory=UsageStats)
    raw_output: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "slide_id": self.slide_id,
            "agent_name": self.agent_name,
            "question": self.question,
            "choices": self.choices,
            "ground_truth": self.ground_truth,
            "pred_answer": self.pred_answer,
            "pred_choice_idx": self.pred_choice_idx,
            "is_correct": self.is_correct,
            "explanation": self.explanation,
            "num_steps": len(self.trajectory),
            "num_visited_rois": len(self.visited_rois),
            "trajectory": [s.to_dict() for s in self.trajectory],
            "visited_rois": [r.to_dict() for r in self.visited_rois],
            "usage": self.usage.to_dict(),
            "raw_output": self.raw_output,
            "metadata": self.metadata,
        }
