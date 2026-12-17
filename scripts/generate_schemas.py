"""Regenerate or verify public schemas from the authoritative runtime contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pydantic import BaseModel

from nrly.artifacts import TensorArtifact
from nrly.contracts import (
    CaptureSpec,
    DiagnosticSpec,
    ExperimentSpec,
    ModelSpec,
    ProgramSpec,
    RunRecord,
    TaskAdapterSpec,
    WeightOperationSpec,
    WeightReadSpec,
)
from nrly.decision_cli import DecisionExperiment
from nrly.decision_contracts import DecisionAssessment, DecisionProtocol, DecisionRun
from nrly.decision_handoff import ShadowHandoff
from nrly.deployment import PatchManifest, PortablePatchManifest
from nrly.dial_influence import DialInfluence
from nrly.exploration import DialExploration
from nrly.investigation import Investigation, InvestigationRequest
from nrly.lever_app import DeriveRequest, DialRequest, LegendRequest, RefereeRequest
from nrly.lever_assessment import LeverAssessment
from nrly.lever_contracts import Dial, LeverEntry, RecipeSpec
from nrly.lever_planning import LeverExecutionPlan
from nrly.lineage import EditRevision, SequentialReport
from nrly.search import SearchRequest, SearchResult
from nrly.study_contracts import (
    AttemptRecord,
    CandidateSpec,
    ComparatorSpec,
    StudyAssessment,
    StudyBudget,
    StudyRecord,
    StudySpec,
)

SCHEMAS: dict[str, type[BaseModel]] = {
    "decision-experiment": DecisionExperiment,
    "decision-protocol": DecisionProtocol,
    "decision-run": DecisionRun,
    "decision-assessment": DecisionAssessment,
    "shadow-handoff": ShadowHandoff,
    "diagnostics": DiagnosticSpec,
    "capture": CaptureSpec,
    "task-adapter": TaskAdapterSpec,
    "comparator": ComparatorSpec,
    "tensor-artifact": TensorArtifact,
    "edit-revision": EditRevision,
    "patch": PatchManifest,
    "portable-patch": PortablePatchManifest,
    "lever": LeverEntry,
    "dial": Dial,
    "dial-exploration": DialExploration,
    "dial-influence": DialInfluence,
    "investigation": Investigation,
    "investigation-request": InvestigationRequest,
    "lever-assessment": LeverAssessment,
    "lever-execution-plan": LeverExecutionPlan,
    "recipe": RecipeSpec,
    "lever-derive-request": DeriveRequest,
    "lever-dial-request": DialRequest,
    "lever-search-request": SearchRequest,
    "lever-search": SearchResult,
    "lever-referee-request": RefereeRequest,
    "lever-legend-request": LegendRequest,
    "sequential-report": SequentialReport,
    "experiment": ExperimentSpec,
    "model": ModelSpec,
    "program": ProgramSpec,
    "run": RunRecord,
    "weight-read": WeightReadSpec,
    "weight-operation": WeightOperationSpec,
    "candidate": CandidateSpec,
    "study": StudySpec,
    "study-budget": StudyBudget,
    "study-record": StudyRecord,
    "study-attempt": AttemptRecord,
    "study-assessment": StudyAssessment,
}
DESTINATION = Path(__file__).resolve().parents[1] / "schemas"


def schema_text(model: type[BaseModel]) -> str:
    schema = model.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return json.dumps(schema, indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on drift without writing files")
    args = parser.parse_args()
    stale: list[str] = []
    for name, model in SCHEMAS.items():
        path = DESTINATION / f"{name}.schema.json"
        expected = schema_text(model)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                stale.append(path.name)
        else:
            DESTINATION.mkdir(exist_ok=True)
            path.write_text(expected, encoding="utf-8")
    if stale:
        raise SystemExit(
            "Public schema drift: " + ", ".join(stale) + ". Run scripts/generate_schemas.py."
        )
    print(f"{'Verified' if args.check else 'Generated'} {len(SCHEMAS)} public schemas")


if __name__ == "__main__":
    main()
