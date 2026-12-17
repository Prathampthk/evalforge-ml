from types import SimpleNamespace

import pytest

from evaluation.judge_metadata import judge_accounting, judge_identity, prompt_manifest
from evaluation.run_ragas import _extract_scores, _score_coverage


def test_judge_accounting_known_rates_and_missing_usage(monkeypatch):
    monkeypatch.setenv("JUDGE_INPUT_USD_PER_MILLION", "2")
    monkeypatch.setenv("JUDGE_OUTPUT_USD_PER_MILLION", "4")
    result = SimpleNamespace(total_tokens=lambda: SimpleNamespace(input_tokens=1000, output_tokens=500))
    accounting = judge_accounting(result)
    assert accounting["estimated_judge_usd"] == pytest.approx(0.004)
    result.total_tokens = lambda: SimpleNamespace(input_tokens=0, output_tokens=0)
    assert judge_accounting(result)["estimated_judge_usd"] is None
    assert judge_accounting(result)["provider_reported_input_tokens"] is None


def test_unknown_price_is_not_zero_cost(monkeypatch):
    monkeypatch.delenv("JUDGE_INPUT_USD_PER_MILLION", raising=False)
    monkeypatch.delenv("JUDGE_OUTPUT_USD_PER_MILLION", raising=False)
    result = SimpleNamespace(total_tokens=lambda: SimpleNamespace(input_tokens=1000, output_tokens=500))
    assert judge_accounting(result)["estimated_judge_usd"] is None
    assert judge_identity()["false_positive_rate"] is None


def test_prompt_hashes_are_stable_and_scores_reject_infinity():
    prompt = SimpleNamespace(to_string=lambda: "static criteria")
    metric = SimpleNamespace(name="faithfulness", get_prompts=lambda: {"criteria": prompt})
    assert prompt_manifest([metric]) == prompt_manifest([metric])
    result = SimpleNamespace(_repr_dict={"a": float("inf"), "b": 0.9}, scores=[{"a": float("inf"), "b": 0.9}])
    assert _extract_scores(result) == {"a": None, "b": 0.9}
    assert _score_coverage(result) == {"a": 0, "b": 1}


def test_ragas_cache_column_mismatch_fails_before_judge(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def forbid_ragas(name, *args, **kwargs):
        if name == "ragas" or name.startswith("ragas."):
            raise AssertionError("Invalid caches must be rejected before importing RAGAS")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_ragas)
    from evaluation.run_ragas import run_scoring_stage

    cache = {
        "questions": ["fixture"],
        "answers": [],
        "contexts": [[]],
        "references": ["reference"],
        "latencies_ms": [1],
        "consistency": [0.5],
    }
    with pytest.raises(ValueError, match="mismatched lengths"):
        run_scoring_stage(cache, tmp_path / "result.json")


def test_resume_rejects_stale_dataset_before_scoring(tmp_path):
    import json
    from evaluation.run_ragas import run

    corpus = tmp_path / "corpus.json"
    dataset = tmp_path / "queries.jsonl"
    corpus.write_text("changed corpus")
    dataset.write_text("changed query")
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"provenance": {"corpus_sha256": "old", "dataset_sha256": "old"}}))
    with pytest.raises(ValueError, match="cache corpus/dataset mismatch"):
        run(corpus, dataset, tmp_path / "output.json", None, cache, resume=True)


def test_installed_ragas_judge_integrations_import():
    # RAGAS imports nest_asyncio, which globally patches the loop. Verify real imports in an
    # isolated interpreter so this smoke test cannot alter later FastAPI/AnyIO tests.
    import subprocess
    import sys
    import importlib.util
    import os

    if importlib.util.find_spec("ragas") is None:
        assert os.getenv("EVALFORGE_REQUIRE_RAGAS") != "1", "Optional CI job must install requirements-ragas.txt"
        from evaluation.run_ragas import _require_judge_dependencies, OptionalJudgeDependencyError

        with pytest.raises(OptionalJudgeDependencyError, match="requirements-ragas.txt"):
            _require_judge_dependencies()
        return

    code = """
from ragas import evaluate, EvaluationDataset, RunConfig
from ragas.cost import get_token_usage_for_openai
from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from evaluation.judge_metadata import prompt_manifest
assert callable(evaluate) and callable(get_token_usage_for_openai)
assert EvaluationDataset and RunConfig and ChatOpenAI and HuggingFaceEmbeddings
metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
assert len(prompt_manifest(metrics)) == 5
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_missing_judge_dependency_has_actionable_error(monkeypatch):
    from evaluation.run_ragas import _require_judge_dependencies, OptionalJudgeDependencyError

    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(OptionalJudgeDependencyError, match="python -m pip install -r requirements-ragas.txt"):
        _require_judge_dependencies()


def test_ragas_evaluation_with_local_text_judge():
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("ragas") is None:
        from evaluation.run_ragas import _require_judge_dependencies, OptionalJudgeDependencyError

        with pytest.raises(OptionalJudgeDependencyError):
            _require_judge_dependencies()
        return
    code = """
import socket
import os
import langchain_huggingface
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models.fake import FakeListLLM
from ragas import EvaluationDataset, evaluate, RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness
from evaluation.run_ragas import _extract_scores, _score_coverage, _build_judge
def forbid_network(*args, **kwargs):
    raise AssertionError("The local RAGAS SDK test must not make network calls")
socket.socket.connect = forbid_network
def local_embeddings(**kwargs):
    assert kwargs["model_name"] == "BAAI/bge-large-en-v1.5"
    assert kwargs["encode_kwargs"] == {"normalize_embeddings": True}
    return DeterministicFakeEmbedding(size=4)
langchain_huggingface.HuggingFaceEmbeddings = local_embeddings
os.environ["OPENAI_API_KEY"] = "test-not-a-real-key"
os.environ["LLM_BASE_URL"] = "http://127.0.0.1:9/v1"
os.environ["LLM_MODEL"] = "gpt-4o-mini"
judge_llm, judge_embeddings = _build_judge()
assert judge_llm.langchain_llm.model_name == "gpt-4o-mini"
assert len(judge_embeddings.embed_query("fixture")) == 4
llm = LangchainLLMWrapper(FakeListLLM(responses=[
    '{"statements": ["Paris is the capital of France."]}',
    '{"statements": [{"statement": "Paris is the capital of France.", "reason": "In context.", "verdict": 1}]}'
]))
dataset = EvaluationDataset.from_list([{
    "user_input": "What is the capital of France?",
    "response": "Paris is the capital of France.",
    "retrieved_contexts": ["Paris is the capital of France."]
}])
result = evaluate(dataset=dataset, metrics=[Faithfulness()], llm=llm,
    run_config=RunConfig(max_workers=1, timeout=20, max_retries=0),
    raise_exceptions=True, show_progress=False)
assert _extract_scores(result) == {"faithfulness": 1.0}
assert _score_coverage(result) == {"faithfulness": 1}
"""
    environment = {**os.environ, "RAGAS_DO_NOT_TRACK": "true", "LANGSMITH_TRACING": "false"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=environment)
    assert result.returncode == 0, result.stderr
