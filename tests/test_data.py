import copy
import hashlib
import json
from unittest.mock import Mock

import pytest

from htrpo import data


@pytest.mark.parametrize("text,answer", [
    (r"Reasoning: 18, 42. Therefore \boxed{42}.", 42),
    (r"\boxed{00042}", "042"),
    (r"\boxed { +42 }", 42),
    (r"\boxed{-3}", "-03"),
    (r"\boxed{-0}", 0),
    (r"\boxed{17} then \boxed{42}", 42),
    (r"<think>\boxed{9}</think>Final: \boxed{42}", 42),
    (r"reasoning already opened in prompt</think>\boxed{42}", 42),
])
def test_reward_exact_integer(text, answer):
    assert data.reward(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    "42", "Reasoning used 42 and 17.", "Answer: 42", "#### 42", "",
    r"\boxed{41}", r"\boxed{42.0}", r"\boxed{4.2e1}",
    r"\boxed{6*7}", r"\boxed{\frac{84}{2}}", r"\boxed{42 or 17}",
    r"\boxed{x=42}", r"\boxed{42 units}", r"\boxed{{42}}",
    r"\boxed{4,2}", r"\boxed{42} then \boxed{41}",
    r"\boxed{42} then \boxed{", r"\boxed{42} then \boxed{no answer}",
    r"<think>\boxed{42}</think>No final answer.", r"<think>\boxed{42}",
    r"\boxed{42} then \boxed nope", r"\boxed{42", r"\boxed{+ 42}",
])
def test_reward_never_extracts_reasoning_numbers(text):
    assert data.reward(text, 42) == -1.0


@pytest.mark.parametrize("answer", [True, None, 42.0, "42.0", "42 or 17", r"\boxed{42}"])
def test_reward_rejects_bad_reference(answer):
    with pytest.raises(ValueError):
        data.reward(r"\boxed{42}", answer)


def test_prompt_uses_native_template_default_thinking():
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = [1, 2, 3]
    assert data.prompt_tokens(tokenizer, "Find x.") == [1, 2, 3]
    tokenizer.apply_chat_template.assert_called_once_with(
        [{"role": "user", "content": "Find x.\n\n" + data.PROMPT}],
        tokenize=True, add_generation_prompt=True,
    )
    assert r"\boxed{}" in data.PROMPT
    assert "integer" in data.PROMPT


def test_normalization_preserves_math_case():
    assert data._normalize_question("  Find\n x\t+\u00a0y ") == "Find x + y"
    assert data._normalize_question("Find X") != data._normalize_question("Find x")


@pytest.mark.parametrize("records", [
    [], [{}], [None], [{"id": "1", "question": "Q"}],
    [{"id": "1", "question": "", "answer": 1}],
    [{"id": "1", "question": "Q", "answer": True}],
    [{"id": "1", "question": "Q", "answer": "1.0"}],
    [{"id": "", "question": "Q", "answer": 1}],
    [{"id": "1", "question": "Q", "answer": 1}] * 2,
])
def test_load_records_validates(tmp_path, records):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    with pytest.raises(ValueError):
        data.load_records(path)


def test_load_records_roundtrip(tmp_path):
    rows = [{"id": "a", "question": "Q", "answer": -3},
            {"id": "b", "question": "P", "answer": "007"}]
    path = tmp_path / "valid.jsonl"
    path.write_text("\n" + "\n\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert data.load_records(path) == rows


def _dapo_row(question, answer, index, evaluation=False):
    extra = {"index": index}
    if evaluation:
        extra.update(raw_problem=question, split=None)
    return {
        "data_source": "math_dapo", "ability": "MATH",
        "prompt": [{"role": "user", "content": data._PREFIX + question + data._SUFFIX}],
        "reward_model": {"ground_truth": str(answer), "style": "rule-lighteval/MATH_v2"},
        "extra_info": extra,
    }


@pytest.fixture
def sources(tmp_path, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    rows = [
        [_dapo_row("Training question", -3, "train-1"),
         _dapo_row("Training  question", -3, "train-1"),
         _dapo_row("  AIME2024\n question 0 ", 0, "leak-24"),
         _dapo_row("AIME2025-I\tquestion 0", 0, "leak-25")],
        [_dapo_row(f"AIME2024 question {i}", i, i, True) for i in range(30)] * 2,
        [{"question": f"AIME2025-I question {i}", "answer": str(i)} for i in range(15)],
        [{"question": f"AIME2025-II question {i}",
          "answer": r"336^\circ" if i == 4 else str(i)} for i in range(15)],
    ]
    specs = copy.deepcopy(data.SOURCES)
    paths = {}
    for source, source_rows in zip(specs, rows):
        path = tmp_path / source["file"].rsplit("/", 1)[-1]
        if path.suffix == ".parquet":
            pq.write_table(pa.Table.from_pylist(source_rows), path)
        else:
            path.write_text("\n".join(map(json.dumps, source_rows)), encoding="utf-8")
        source["rows"] = len(source_rows)
        source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths[source["file"]] = path
    monkeypatch.setattr(data, "SOURCES", specs)
    download = Mock(side_effect=lambda source: paths[source["file"]])
    monkeypatch.setattr(data, "_download", download)
    return specs, paths, download


def test_prepare_deduplicates_and_removes_eval_leaks(tmp_path, sources):
    root = tmp_path / "prepared"
    manifest = data.prepare(root)
    assert manifest["counts"]["train"] == {
        "raw": 4, "duplicates_removed": 1, "evaluation_overlap_removed": 2, "kept": 1,
        "unique_questions": 1, "conflicting_answer_questions": 0,
    }
    assert manifest["counts"]["aime2024"] == {
        "raw": 60, "duplicates_removed": 30, "kept": 30,
    }
    assert manifest["counts"]["aime2025"]["kept"] == 30
    assert data.load_records(root / "train.jsonl")[0]["answer"] == -3
    assert data.load_records(root / "aime2025.jsonl")[19]["answer"] == 336
    for name in data._OUTPUTS:
        path = root / f"{name}.jsonl"
        assert manifest["files"][path.name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads((root / "manifest.json").read_text()) == manifest


def test_prepare_is_offline_idempotent(tmp_path, sources):
    root = tmp_path / "prepared"
    manifest = data.prepare(root)
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()}
    sources[2].side_effect = AssertionError("No download on unchanged manifest")
    assert data.prepare(root) == manifest
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.iterdir()} == before


@pytest.mark.parametrize("change", ["revision", "hash", "missing", "prompt"])
def test_prepare_refuses_changes_without_overwrite(tmp_path, sources, monkeypatch, change):
    root = tmp_path / "prepared"
    data.prepare(root)
    if change == "revision":
        sources[0][0]["revision"] = "0" * 40
    elif change == "hash":
        (root / "train.jsonl").write_text("modified\n")
    elif change == "missing":
        (root / "train.jsonl").unlink()
    else:
        monkeypatch.setattr(data, "PROMPT", "Changed prompt")
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(FileExistsError):
        data.prepare(root)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_prepare_refuses_nonempty_output(tmp_path, sources):
    root = tmp_path / "prepared"
    root.mkdir()
    (root / "train.jsonl").write_text("existing")
    with pytest.raises(FileExistsError):
        data.prepare(root)
    sources[2].assert_not_called()
    assert (root / "train.jsonl").read_text() == "existing"


def test_prepare_checks_source_hash(tmp_path, sources):
    sources[0][0]["sha256"] = "0" * 64
    root = tmp_path / "prepared"
    with pytest.raises(ValueError, match="SHA-256"):
        data.prepare(root)
    assert not root.exists()


def test_prepare_checks_source_row_count(tmp_path, sources):
    sources[0][0]["rows"] += 1
    with pytest.raises(ValueError, match="row count"):
        data.prepare(tmp_path / "prepared")


def test_distinct_training_source_ids_are_preserved(tmp_path, sources, monkeypatch):
    original = data._source_rows

    def changed(path):
        for i, row in enumerate(original(path)):
            if path == sources[1][sources[0][0]["file"]] and i == 1:
                row["extra_info"]["index"] = "distinct-source-id"
                row["reward_model"]["ground_truth"] = "17"
            yield row

    monkeypatch.setattr(data, "_source_rows", changed)
    root = tmp_path / "prepared"
    manifest = data.prepare(root)
    assert [r["answer"] for r in data.load_records(root / "train.jsonl")] == [-3, 17]
    assert manifest["counts"]["train"]["conflicting_answer_questions"] == 1


@pytest.mark.parametrize("failure", ["conflict", "missing_question", "wrapper", "answer"])
def test_prepare_rejects_bad_sources(tmp_path, sources, monkeypatch, failure):
    original = data._source_rows

    def changed(path):
        for i, row in enumerate(original(path)):
            if path == sources[1][sources[0][1]["file"]]:
                if failure == "conflict" and i == 30:
                    row["reward_model"]["ground_truth"] = "999"
                elif failure == "missing_question":
                    row = _dapo_row("Same question", 0, 0, True)
                elif failure == "wrapper" and i == 0:
                    row["prompt"][0]["content"] = "Changed wrapper"
                elif failure == "answer" and i == 0:
                    row["reward_model"]["ground_truth"] = "reasoning: 42"
            yield row

    monkeypatch.setattr(data, "_source_rows", changed)
    root = tmp_path / "prepared"
    with pytest.raises(ValueError):
        data.prepare(root)
    assert not root.exists()


def test_hf_download_uses_immutable_revision(monkeypatch, tmp_path):
    hub = pytest.importorskip("huggingface_hub")
    download = Mock(return_value=str(tmp_path / "source.parquet"))
    monkeypatch.setattr(hub, "hf_hub_download", download)
    for source in data.SOURCES:
        data._download(source)
        assert len(source["revision"]) == 40
        download.assert_called_with(
            repo_id=source["dataset"], repo_type="dataset", filename=source["file"],
            revision=source["revision"],
        )


def test_cli_output_option(monkeypatch, tmp_path, capsys):
    prepare = Mock(return_value={"counts": {"train": {"kept": 10}}})
    monkeypatch.setattr(data, "prepare", prepare)
    monkeypatch.setattr("sys.argv", ["htrpo.data", "--output", str(tmp_path)])
    data.main()
    prepare.assert_called_once_with(tmp_path)
    assert json.loads(capsys.readouterr().out) == {"train": {"kept": 10}}
