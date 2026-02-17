"""Metrics logging utilities for tracking RAG performance."""
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class QueryMetrics:
    """Metrics for a single query."""
    query: str
    mode: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieval_time_ms: float = 0.0
    total_latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    reasoning_trace: Optional[List[Dict[str, Any]]] = None
    
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'mode': self.mode,
            'prompt_tokens': self.prompt_tokens,
            'completion_tokens': self.completion_tokens,
            'total_tokens': self.total_tokens,
            'retrieval_time_ms': round(self.retrieval_time_ms, 2),
            'total_latency_ms': round(self.total_latency_ms, 2),
            'timestamp': self.timestamp,
            'reasoning_trace': self.reasoning_trace,
        }


class MetricsLogger:
    """Logger for tracking metrics across queries."""
    
    def __init__(self):
        self.metrics_history: List[QueryMetrics] = []
        self.current_metrics: Optional[QueryMetrics] = None
    
    def start_query(self, query: str, mode: str):
        """Start tracking a new query."""
        self.current_metrics = QueryMetrics(query=query, mode=mode)
        self._start_time = time.time()
        self._retrieval_start_time = None
    
    def start_retrieval(self):
        """Mark the start of retrieval phase."""
        self._retrieval_start_time = time.time()
    
    def end_retrieval(self):
        """Mark the end of retrieval phase."""
        if self._retrieval_start_time and self.current_metrics:
            self.current_metrics.retrieval_time_ms = (
                time.time() - self._retrieval_start_time
            ) * 1000
    
    def log_tokens(self, prompt_tokens: int, completion_tokens: int):
        """Log token usage."""
        if self.current_metrics:
            self.current_metrics.prompt_tokens = prompt_tokens
            self.current_metrics.completion_tokens = completion_tokens
    
    def log_reasoning_trace(self, trace: List[Dict[str, Any]]):
        """Log reasoning trace for agentic modes."""
        if self.current_metrics:
            self.current_metrics.reasoning_trace = trace
    
    def end_query(self) -> QueryMetrics:
        """End tracking current query and return metrics."""
        if self.current_metrics:
            self.current_metrics.total_latency_ms = (
                time.time() - self._start_time
            ) * 1000
            self.metrics_history.append(self.current_metrics)
            metrics = self.current_metrics
            self.current_metrics = None
            return metrics
        return None
    
    def get_current_metrics(self) -> Optional[QueryMetrics]:
        """Get metrics for current query."""
        return self.current_metrics
    
    def get_last_two_metrics(self) -> tuple[Optional[QueryMetrics], Optional[QueryMetrics]]:
        """Get the last two metrics for comparison."""
        if len(self.metrics_history) >= 2:
            return self.metrics_history[-2], self.metrics_history[-1]
        elif len(self.metrics_history) == 1:
            return None, self.metrics_history[-1]
        return None, None
    
    def get_all_metrics(self) -> List[Dict[str, Any]]:
        """Get all metrics as list of dicts."""
        return [m.to_dict() for m in self.metrics_history]
