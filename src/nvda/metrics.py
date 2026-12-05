"""Prometheus metrics for the NVDA service.

Required by the contract:
  nvda_predictions_total{status="PREDICTED"|"ABSTAINED"}  accepted records (local decisions offline)
  nvda_data_validation_failures_total                     invalid bars seen in received snapshots
  nvda_drift_detected                                     0/1 from the latest DRIFT_CHECK
  nvda_model_retrains_total{outcome}                      promoted | rejected | failed | blocked
  nvda_prediction_latency_seconds                         event processing time, polling excluded
  nvda_submission_failures_total                          failed prediction POST attempts
Additional (computed at scrape time from the agent, so they are correct even before the first event):
  nvda_agent_ready, nvda_model_info{model_version}, nvda_agent_phase{phase},
  nvda_training_in_progress, nvda_events_processed, nvda_evidence_pending,
  nvda_evidence_delivery_failures_total, nvda_drift_statistic, nvda_drift_threshold,
  nvda_latest_probability_up, nvda_matured_predictions, nvda_matured_brier{model="model"|"baseline"}

A registry per app instance keeps tests independent. No label ever carries a secret.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from prometheus_client import (CollectorRegistry, Counter, GCCollector, Gauge, Histogram, PlatformCollector,
                               ProcessCollector, disable_created_metrics)
from prometheus_client.core import GaugeMetricFamily

from nvda import policy

if TYPE_CHECKING:
    from nvda.agent import Agent

PHASES = ("WAITING", "OPEN", "CLOSED", "FINISHED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed", "blocked")
disable_created_metrics()   # drop *_created series: they add noise to dashboards


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        ProcessCollector(registry=r)
        PlatformCollector(registry=r)
        GCCollector(registry=r)
        self.predictions = Counter("nvda_predictions_total", "Accepted prediction records by status",
                                   ["status"], registry=r)
        self.validation_failures = Counter("nvda_data_validation_failures_total",
                                           "Invalid bars found in received snapshots", registry=r)
        self.drift = Gauge("nvda_drift_detected", "1 if the latest drift/bias check detected drift", registry=r)
        self.retrains = Counter("nvda_model_retrains_total", "Retraining runs by outcome", ["outcome"], registry=r)
        self.latency = Histogram("nvda_prediction_latency_seconds",
                                 "Event processing duration (fetch to submission), polling excluded",
                                 buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90), registry=r)
        self.submission_failures = Counter("nvda_submission_failures_total",
                                           "Failed prediction POST attempts (any non-2xx or transport error)",
                                           registry=r)
        self.evidence_failures = Counter("nvda_evidence_delivery_failures_total",
                                         "Failed agent-event POST attempts", registry=r)
        for s in ("PREDICTED", "ABSTAINED"):
            self.predictions.labels(status=s)
        for o in RETRAIN_OUTCOMES:
            self.retrains.labels(outcome=o)
        self.drift.set(0)

    def bind(self, agent: "Agent") -> None:
        """Seed counters from durable state (they survive restarts) and add scrape-time gauges.

        Called again when the console replaces the agent (remote connect/disconnect): the
        collector is re-pointed and counters are not seeded twice (they stay monotonic).
        """
        self.drift.set(1 if agent.status.get("drift_detected") else 0)
        collector = getattr(self, "_collector", None)
        if collector is not None:
            collector.agent = agent
            return
        for sub in agent.state.get("submissions", {}).values():
            if sub.get("status") == "ACCEPTED":
                self.predictions.labels(status=sub["payload"]["status"]).inc()
        self._collector = _AgentCollector(agent)
        self.registry.register(self._collector)


class _AgentCollector:
    def __init__(self, agent: "Agent"):
        self.agent = agent

    def collect(self):
        a = self.agent
        st = a.get_status()
        g = GaugeMetricFamily("nvda_agent_ready", "1 if a verified serving model is loaded")
        g.add_metric([], 1.0 if a.ready() else 0.0)
        yield g
        g = GaugeMetricFamily("nvda_model_info", "Serving model version (value is always 1)",
                              labels=["model_version"])
        g.add_metric([st.get("model_version") or "none"], 1.0)
        yield g
        g = GaugeMetricFamily("nvda_agent_phase", "Current replay phase (1 = active)", labels=["phase"])
        for p in PHASES:
            g.add_metric([p], 1.0 if st.get("phase") == p else 0.0)
        yield g
        g = GaugeMetricFamily("nvda_training_in_progress", "1 while a retraining run is executing")
        g.add_metric([], 1.0 if st.get("training") else 0.0)
        yield g
        g = GaugeMetricFamily("nvda_events_processed", "Events with a local decision in this session")
        g.add_metric([], float(st.get("events_processed") or 0))
        yield g
        pending = sum(1 for v in a.state.get("evidence", {}).values() if v.get("status") == "PENDING")
        g = GaugeMetricFamily("nvda_evidence_pending", "Agent-events not yet accepted by the central API")
        g.add_metric([], float(pending))
        yield g
        g = GaugeMetricFamily("nvda_drift_threshold", "Frozen CUSUM decision threshold h")
        g.add_metric([], policy.CUSUM_H)
        yield g
        if st.get("drift_statistic") is not None:
            g = GaugeMetricFamily("nvda_drift_statistic", "Max CUSUM statistic of the latest drift check")
            g.add_metric([], float(st["drift_statistic"]))
            yield g
        lp = a.latest_prediction or {}
        if lp.get("probability_up") is not None:
            g = GaugeMetricFamily("nvda_latest_probability_up", "probability_up of the latest decision")
            g.add_metric([], float(lp["probability_up"]))
            yield g
        g = GaugeMetricFamily("nvda_matured_predictions", "Predictions whose outcome is now known")
        g.add_metric([], float(st.get("matured_predictions") or 0))
        yield g
        if st.get("matured_model_brier") is not None:
            g = GaugeMetricFamily("nvda_matured_brier", "Brier on matured predictions", labels=["model"])
            g.add_metric(["model"], float(st["matured_model_brier"]))
            g.add_metric(["baseline"], float(st["matured_baseline_brier"]))
            yield g


class PrometheusHooks:
    """AgentHooks implementation that updates the Prometheus metrics."""

    def __init__(self, m: Metrics):
        self.m = m

    def prediction(self, status: str) -> None:
        self.m.predictions.labels(status=status).inc()

    def latency(self, seconds: float) -> None:
        self.m.latency.observe(seconds)

    def validation_failures(self, n: int) -> None:
        self.m.validation_failures.inc(n)

    def drift(self, detected: bool) -> None:
        self.m.drift.set(1 if detected else 0)

    def retrain(self, outcome: str) -> None:
        if outcome in RETRAIN_OUTCOMES:
            self.m.retrains.labels(outcome=outcome).inc()

    def submission_failure(self) -> None:
        self.m.submission_failures.inc()

    def evidence_failure(self) -> None:
        self.m.evidence_failures.inc()

    def model_loaded(self, version: str | None) -> None: ...

    def event_seen(self, phase: str) -> None: ...
