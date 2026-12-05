"""Model training, evaluation, quality gate and versioned registry.

Leakage safety:
- labels at t use close[t+1]; rows without a next close are never trained on;
- selection folds and the gate holdout are strictly later than the rows they are fit on;
- trained_through = last date whose close entered fitting (incl. as a label), <= as_of.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nvda import policy
from nvda.data import make_labels
from nvda.features import FEATURE_COLUMNS, build_features

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")  # silence joblib core-count probe on Windows


# --------------------------------------------------------------------------- candidates
def _logreg(c: float) -> Callable[[], Any]:
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


FAMILIES: dict[str, Callable[[], Any]] = {
    "logreg_c0.001": _logreg(0.001),
    "logreg_c0.003": _logreg(0.003),
    "logreg_c0.01": _logreg(0.01),
    "rf_depth3": lambda: RandomForestClassifier(
        n_estimators=200, max_depth=3, min_samples_leaf=50, random_state=policy.RANDOM_SEED, n_jobs=1
    ),
}
assert tuple(FAMILIES) == policy.CANDIDATE_FAMILIES


# --------------------------------------------------------------------------- dataset
@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    dates: pd.Series          # date of each labeled row t
    last_date: str            # last date present in the input (its close is the last label)
    all_y: pd.Series          # labels aligned with X rows, for baseline computation


def make_dataset(df: pd.DataFrame) -> Dataset:
    """Labeled rows with complete features, in chronological order."""
    feats = build_features(df)
    y = make_labels(df)
    mask = feats.notna().all(axis=1) & y.notna()
    X = feats[mask].reset_index(drop=True)
    yy = y[mask].astype(int).reset_index(drop=True)
    return Dataset(X=X, y=yy, dates=df.loc[mask, "date"].reset_index(drop=True),
                   last_date=str(df["date"].iloc[-1]), all_y=yy)


def baseline_probs(y: pd.Series, start: int, stop: int) -> np.ndarray:
    """Instructor baseline for rows [start, stop): UP fraction over the previous <=60 labels."""
    lo, hi = policy.BASELINE_CLIP
    out = []
    for i in range(start, stop):
        w = y.iloc[max(0, i - policy.BASELINE_WINDOW):i]
        out.append(float(np.clip(w.mean(), lo, hi)) if len(w) else 0.5)
    return np.array(out)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    both = len(set(y.tolist())) == 2
    return {
        "n": int(len(y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)) if both else None,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "up_rate": float(y.mean()),
        "mean_p": float(p.mean()),
    }


def _fit(family: str, X: pd.DataFrame, y: pd.Series):
    return FAMILIES[family]().fit(X, y)


def _proba(est, X: pd.DataFrame) -> np.ndarray:
    lo, hi = policy.PROBA_CLIP
    return np.clip(est.predict_proba(X[FEATURE_COLUMNS])[:, 1], lo, hi)


def walk_forward(ds: Dataset, family: str, end: int, folds: int, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Expanding-window evaluation on rows [end - folds*block, end); each fold fits on all earlier rows."""
    start = max(policy.MIN_TRAIN_ROWS, end - folds * block)
    ps, ys = [], []
    for s in range(start, end, block):
        e = min(s + block, end)
        est = _fit(family, ds.X.iloc[:s], ds.y.iloc[:s])
        ps.append(_proba(est, ds.X.iloc[s:e]))
        ys.append(ds.y.iloc[s:e].to_numpy())
    if not ps:
        return np.array([]), np.array([])
    return np.concatenate(ps), np.concatenate(ys)


# --------------------------------------------------------------------------- artifact
@dataclass
class ModelBundle:
    estimator: Any
    family: str
    version: str
    trained_through: str
    feature_columns: list[str] = field(default_factory=lambda: list(FEATURE_COLUMNS))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _proba(self.estimator, X)


def save_bundle(bundle: ModelBundle, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return file_sha256(path)


def load_bundle(path: Path) -> ModelBundle:
    return joblib.load(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- quality gate
@dataclass
class GateResult:
    passed: bool
    checks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": self.checks}


def quality_gate(
    holdout_y: np.ndarray,
    cand_p: np.ndarray,
    base_p: np.ndarray,
    inc_p: np.ndarray | None,
    n_train_rows: int,
    roundtrip_ok: bool,
    inc_mask: np.ndarray | None = None,
    inc_note: str | None = None,
) -> GateResult:
    """Frozen promotion criteria (see policy.py / DECISIONS.md). All checks must pass.

    The incumbent is compared only on holdout rows it was not trained on (`inc_mask`);
    scoring it on its own training rows would unfairly favour it.
    """
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, value: Any, threshold: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "value": value, "threshold": threshold})

    add("min_train_rows", n_train_rows >= policy.MIN_TRAIN_ROWS, n_train_rows, policy.MIN_TRAIN_ROWS)
    finite = bool(len(cand_p)) and bool(np.all(np.isfinite(cand_p))) and bool(np.all((cand_p >= 0) & (cand_p <= 1)))
    add("finite_probabilities_in_0_1", finite, finite, True)
    add("artifact_roundtrip_identical", roundtrip_ok, roundtrip_ok, True)
    if finite:
        max_logit = float(np.max(np.abs(np.log(cand_p / (1 - cand_p)))))
        add("max_abs_logit", max_logit <= policy.GATE_MAX_ABS_LOGIT, round(max_logit, 4), policy.GATE_MAX_ABS_LOGIT)
        cb = float(brier_score_loss(holdout_y, cand_p))
        bb = float(brier_score_loss(holdout_y, base_p))
        add("brier_vs_baseline", cb <= bb * policy.GATE_MAX_BRIER_VS_BASELINE,
            {"candidate": round(cb, 6), "baseline": round(bb, 6)},
            f"candidate <= baseline x {policy.GATE_MAX_BRIER_VS_BASELINE}")
        if inc_p is not None:
            m = np.ones(len(holdout_y), bool) if inc_mask is None else inc_mask
            ib = float(brier_score_loss(holdout_y[m], inc_p[m]))
            cbm = float(brier_score_loss(holdout_y[m], cand_p[m]))
            add("brier_vs_incumbent", cbm <= ib + policy.GATE_MAX_BRIER_VS_INCUMBENT,
                {"candidate": round(cbm, 6), "incumbent": round(ib, 6), "rows": int(m.sum())},
                f"candidate <= incumbent + {policy.GATE_MAX_BRIER_VS_INCUMBENT} on incumbent out-of-sample rows")
        else:
            add("brier_vs_incumbent", True, inc_note or "no incumbent (bootstrap)", "n/a")
    return GateResult(passed=all(c["passed"] for c in checks), checks=checks)


# --------------------------------------------------------------------------- registry
class Registry:
    """File-based model registry with an explicit serving pointer and fallback history.

    registry.json = {"current": version|None, "models": {version: manifest}, "history": [...]}
    Writes are atomic (temp file + replace) and guarded by a lock.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self._lock = threading.RLock()

    def _read(self) -> dict[str, Any]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"current": None, "models": {}, "history": []}

    def _write(self, doc: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._read()

    def next_version(self) -> str:
        with self._lock:
            n = len(self._read()["models"]) + 1
            return f"nvda-v{n}"

    def current(self) -> dict[str, Any] | None:
        with self._lock:
            doc = self._read()
            return doc["models"].get(doc["current"]) if doc["current"] else None

    def record(self, manifest: dict[str, Any], promote: bool, reason: str) -> None:
        with self._lock:
            doc = self._read()
            old = doc["current"]
            manifest["status"] = "promoted" if promote else "rejected"
            doc["models"][manifest["model_version"]] = manifest
            if promote:
                doc["current"] = manifest["model_version"]
                for v, m in doc["models"].items():
                    if v == old:
                        m["status"] = "superseded"
            doc["history"].append({
                "timestamp_utc": utcnow(), "action": "PROMOTE" if promote else "REJECT",
                "model_version": manifest["model_version"], "previous_serving": old,
                "serving_after": doc["current"], "reason": reason,
            })
            self._write(doc)

    def rollback(self, reason: str) -> str | None:
        """Fallback: serve the most recent earlier promoted/superseded model whose artifact is intact."""
        with self._lock:
            doc = self._read()
            cur = doc["current"]
            candidates = [v for v, m in doc["models"].items()
                          if v != cur and m.get("status") in ("superseded", "promoted")]
            for v in sorted(candidates, key=lambda s: int(s.rsplit("v", 1)[-1]), reverse=True):
                m = doc["models"][v]
                p = self.root / m["model_path"]
                if p.exists() and file_sha256(p) == m["model_sha256"]:
                    if cur:
                        doc["models"][cur]["status"] = "rolled_back"
                    m["status"] = "promoted"
                    doc["current"] = v
                    doc["history"].append({"timestamp_utc": utcnow(), "action": "ROLLBACK",
                                           "model_version": v, "previous_serving": cur,
                                           "serving_after": v, "reason": reason})
                    self._write(doc)
                    return v
            return None

    def load_current(self) -> tuple[ModelBundle, dict[str, Any]] | None:
        """Load the serving model, verifying its hash; falls back if the artifact is corrupt."""
        for _ in range(5):
            m = self.current()
            if not m:
                return None
            p = self.root / m["model_path"]
            if p.exists() and file_sha256(p) == m["model_sha256"]:
                return load_bundle(p), m
            if not self.rollback(f"artifact missing or hash mismatch for {m['model_version']}"):
                return None
        return None


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- training run
@dataclass
class TrainOutcome:
    decision: str                       # "promoted" | "rejected" | "failed" | "blocked"
    model_version: str | None
    manifest: dict[str, Any] | None
    gate: dict[str, Any] | None
    reason: str
    serving_version: str | None
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_family(ds: Dataset, end: int) -> tuple[str, dict[str, Any]]:
    """Pick the family with the lowest walk-forward Brier on rows before `end`."""
    scores: dict[str, Any] = {}
    for fam in policy.CANDIDATE_FAMILIES:
        p, y = walk_forward(ds, fam, end, policy.SELECTION_FOLDS, policy.SELECTION_BLOCK)
        scores[fam] = metrics(y, p) if len(y) else None
    valid = {f: s for f, s in scores.items() if s}
    best = min(valid, key=lambda f: valid[f]["brier"]) if valid else policy.CANDIDATE_FAMILIES[0]
    return best, scores


def train_and_gate(
    df: pd.DataFrame,
    registry: Registry,
    data_sha256: str | None,
    data_version: str,
    trigger: dict[str, Any] | None = None,
    family_override: str | None = None,
    mlflow_uri: str | None = None,
) -> TrainOutcome:
    """Train a candidate on `df`, evaluate it on a recent holdout, gate it, and promote or reject.

    `df` must contain only data visible at decision time (validated, ascending).
    `family_override` is for development tests (e.g. forcing a rejection scenario).
    """
    serving_before = registry.current()
    ds = make_dataset(df)
    n = len(ds.y)
    if n < policy.MIN_TRAIN_ROWS + policy.HOLDOUT_SIZE:
        return TrainOutcome("blocked", None, None, None,
                            f"insufficient labeled rows: {n} < {policy.MIN_TRAIN_ROWS + policy.HOLDOUT_SIZE}",
                            serving_before["model_version"] if serving_before else None)

    split = n - policy.HOLDOUT_SIZE
    family, selection = (family_override, {}) if family_override else select_family(ds, split)

    # 1) evaluation model: fit strictly before the holdout
    eval_est = _fit(family, ds.X.iloc[:split], ds.y.iloc[:split])
    hold_X, hold_y = ds.X.iloc[split:], ds.y.iloc[split:].to_numpy()
    cand_p = _proba(eval_est, hold_X)
    base_p = baseline_probs(ds.y, split, n)
    inc_p, inc_mask, inc_note = None, None, None
    loaded = registry.load_current()
    if loaded:
        # incumbent row t is out-of-sample iff its label (close t+1) was not fitted: t >= trained_through
        oos = (ds.dates.iloc[split:] >= loaded[1]["trained_through"]).to_numpy()
        if oos.sum() >= policy.GATE_MIN_INCUMBENT_OOS:
            inc_p, inc_mask = loaded[0].predict_proba(hold_X), oos
        else:
            inc_note = (f"incumbent {loaded[1]['model_version']} has {int(oos.sum())} out-of-sample holdout rows "
                        f"(< {policy.GATE_MIN_INCUMBENT_OOS}); comparison not assessable, baseline check applies")

    # 2) deployable model: refit on every labeled row (most recent regime included)
    version = registry.next_version()
    final = ModelBundle(estimator=_fit(family, ds.X, ds.y), family=family,
                        version=version, trained_through=ds.last_date)
    path = registry.root / version / "model.joblib"
    sha = save_bundle(final, path)
    reloaded = load_bundle(path)
    roundtrip = bool(np.allclose(reloaded.predict_proba(hold_X), final.predict_proba(hold_X)))

    gate = quality_gate(hold_y, cand_p, base_p, inc_p, split, roundtrip, inc_mask, inc_note)
    cm, bm = metrics(hold_y, cand_p), metrics(hold_y, base_p)
    manifest = {
        "model_version": version,
        "model_path": f"{version}/model.joblib",  # relative to the registry root
        "model_sha256": sha,
        "family": family,
        "features": list(FEATURE_COLUMNS),
        "trained_through": ds.last_date,
        "train_rows": n,
        "first_train_date": str(ds.dates.iloc[0]),
        "data_sha256": data_sha256,
        "data_version": data_version,
        "holdout": {"rows": policy.HOLDOUT_SIZE, "first_date": str(ds.dates.iloc[split]),
                    "last_date": str(ds.dates.iloc[-1])},
        "validation_metrics": {"candidate": cm, "baseline": bm,
                               "incumbent": metrics(hold_y[inc_mask], inc_p[inc_mask]) if inc_p is not None else None,
                               "brier_skill_vs_baseline": 1 - cm["brier"] / bm["brier"] if bm["brier"] else None},
        "selection": selection,
        "gate": gate.to_dict(),
        "incumbent_version": serving_before["model_version"] if serving_before else None,
        "trigger": trigger or {"type": "manual"},
        "created_utc": utcnow(),
    }

    run_id = log_mlflow(manifest, path, mlflow_uri)
    manifest["mlflow_run_id"] = run_id

    if gate.passed:
        reason = "all quality checks passed"
        registry.record(manifest, promote=True, reason=reason)
    else:
        failed = [c["check"] for c in gate.checks if not c["passed"]]
        reason = "failed checks: " + ", ".join(failed)
        registry.record(manifest, promote=False, reason=reason)
    after = registry.current()
    return TrainOutcome("promoted" if gate.passed else "rejected", version, manifest, gate.to_dict(),
                        reason, after["model_version"] if after else None, run_id)


# --------------------------------------------------------------------------- MLflow
def log_mlflow(manifest: dict[str, Any], model_path: Path, uri: str | None) -> str | None:
    """Log a genuine run (params, metrics, lineage tags, artifacts). Never blocks serving."""
    try:
        import mlflow

        if uri:
            mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("nvda-direction")
        vm = manifest["validation_metrics"]
        with mlflow.start_run(run_name=manifest["model_version"]) as run:
            mlflow.log_params({
                "family": manifest["family"], "train_rows": manifest["train_rows"],
                "holdout_rows": manifest["holdout"]["rows"], "features": ",".join(manifest["features"]),
                "trained_through": manifest["trained_through"], "data_version": manifest["data_version"],
            })
            for prefix in ("candidate", "baseline"):
                for k, v in vm[prefix].items():
                    if isinstance(v, (int, float)) and v is not None and math.isfinite(v):
                        mlflow.log_metric(f"holdout_{prefix}_{k}", v)
            if vm["incumbent"]:
                mlflow.log_metric("holdout_incumbent_brier", vm["incumbent"]["brier"])
            if vm["brier_skill_vs_baseline"] is not None:
                mlflow.log_metric("brier_skill_vs_baseline", vm["brier_skill_vs_baseline"])
            for fam, s in (manifest["selection"] or {}).items():
                if s:
                    mlflow.log_metric(f"selection_brier_{fam}", s["brier"])
            mlflow.set_tags({
                "model_version": manifest["model_version"], "model_sha256": manifest["model_sha256"],
                "data_sha256": str(manifest["data_sha256"]), "data_version": manifest["data_version"],
                "label_cutoff": manifest["trained_through"], "gate_passed": str(manifest["gate"]["passed"]),
                "incumbent_version": str(manifest["incumbent_version"]),
                "deployment_status": "promoted" if manifest["gate"]["passed"] else "rejected",
                "trigger": json.dumps(manifest["trigger"])[:5000],
            })
            mlflow.log_artifact(str(model_path), artifact_path="model")
            mlflow.log_dict(manifest, "manifest.json")
            return run.info.run_id
    except Exception as exc:  # MLflow outage must not stop training/serving; recorded in manifest
        manifest["mlflow_error"] = f"{type(exc).__name__}: {exc}"[:500]
        return None
