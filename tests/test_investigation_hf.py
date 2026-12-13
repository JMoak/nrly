"""Real offline transformer workers. Random weights exercise plumbing only."""

from pathlib import Path

import pytest
import torch
from test_wave3_runtime import hf_spec as hf_spec

from nrly.contracts import CaseSpec, GenerationSpec, ModelSpec, digest
from nrly.investigation import Investigation, InvestigationRequest, investigate
from nrly.investigation_runs import WorkPlan
from nrly.lever_app import DeriveRequest, DialRequest, derive_lever, dial_lever, lever_map
from nrly.lever_contracts import LeverSite, RecipeSpec
from nrly.store import read_bundle


def test_paired_comparisons_and_tracing_on_a_local_transformer(
    hf_spec: ModelSpec,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers

    checkpoint = tmp_path / "random"
    tokenizer = transformers.AutoTokenizer.from_pretrained(hf_spec.model_id, local_files_only=True)
    tokenizer.save_pretrained(checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(214)
        model = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                bos_token_id=2,
                eos_token_id=2,
                pad_token_id=1,
                max_position_embeddings=64,
            )
        )
    model.save_pretrained(checkpoint, safe_serialization=True)
    spec = hf_spec.model_copy(update={"model_id": str(checkpoint)})
    root = tmp_path / "store"
    modules = ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"]
    recipe = RecipeSpec(
        behavior="answer",
        positive=[
            CaseSpec(id=f"yes-{i}", input=p)
            for i, p in enumerate(["yes", "hello yes", "user yes", "hello world yes"])
        ],
        negative=[
            CaseSpec(id=f"no-{i}", input=p)
            for i, p in enumerate(["no", "hello no", "user no", "hello world no"])
        ],
        sites=[LeverSite(parameter=m + ".weight", module=m) for m in modules],
    )
    origin = derive_lever(root, DeriveRequest(model=spec, recipe=recipe))
    cases = [
        CaseSpec(
            id=f"probe-{i}",
            input=p,
            expected="yes" if i != 2 else "yes no",
            role="target" if i < 2 else "regression",
        )
        for i, p in enumerate(["hello world", "hello", "user no", "world"])
    ]
    dial = dial_lever(
        root,
        origin["entry_id"],
        DialRequest(
            model=spec,
            cases=cases,
            generation=GenerationSpec(max_new_tokens=2),
            strengths=[1],
            seeds=[37],
            truncation="fail",
        ),
    )
    selection = InvestigationRequest(entry_id=dial["entry_id"], strength=1, positions=[1, 3])
    before = lever_map(root).get(selection.entry_id)
    with monkeypatch.context() as ctx:
        ctx.setattr(
            "nrly.investigation_runs.Runner", lambda *a: pytest.fail("dry run loaded a model")
        )
        plan = investigate(root, selection, trace=True, baselines=True, dry_run=True)
    assert isinstance(plan, WorkPlan)
    assert plan.trace_runs == 4 and plan.diagnostic_forwards == 8
    assert plan.generation_runs == 2 and plan.generation_token_ceiling == 24
    assert plan.trace_arms == ["original", "edited", "random-direction", "wrong-site"]
    result = investigate(root, selection, trace=True, baselines=True)
    assert isinstance(result, Investigation) and result.work == plan
    assert [r.method for r in result.baselines] == ["prompt", "generation"]
    assert len(result.runs) == 6 and all(r.seed == 37 for r in result.runs)
    assert [t.answer_tokens for t in result.traces] == [1, 2]
    assert result.behavior.preview_omitted == 2
    for baseline in result.baselines:
        assert [o.position for o in baseline.outcomes] == [
            r.position for r in result.behavior.observations
        ]
        assert all(o.seed == 37 and o.output is None for o in baseline.outcomes)
    assert "probe-0" not in result.model_dump_json()
    for trace in result.traces:
        assert trace.activation_width == 8
        assert trace.probes[0].changed_elements == 0
        assert trace.probes[0].prompt_activation_delta_l2 == 0
        assert trace.probes[1].prompt_activation_delta_l2 > 0
        assert all(p.changed_elements > 0 for p in trace.probes[1:])
    assert lever_map(root).get(selection.entry_id) == before
    runs = [read_bundle(p) for p in (root / "runs").iterdir()]
    recorded = {digest(run): run for run in runs}
    for evidence in result.runs:
        run = recorded[evidence.run_digest]
        assert run.spec_digest == evidence.spec_digest and run.status == "succeeded"
        assert run.model_identity.fingerprint == result.runtime_fingerprint
        if evidence.arm in ("prompt", "generation"):
            assert run.spec.program.kind == "identity"
            assert len(run.samples) == 4
        else:
            assert all(sample.finish_reason == "teacher_forced" for sample in run.samples)
