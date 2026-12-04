"""Pinned, CPU-only DAPO/AIME preparation and strict integer rewards."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


DATA_ROOT = Path("/gscratch/scrubbed/artin/HTRPO/data")
UPSTREAM = {
    "stable_rl_revision": "c6af1d119c0fe30d16dd9a837d35fdf695acd226",
    "recipe_revision": "21892b9276936efab5375c3f6b8415e472ef7118",
    "preparation": "https://github.com/verl-project/verl-recipe/blob/"
    "21892b9276936efab5375c3f6b8415e472ef7118/dapo/prepare_dapo_data.sh",
    "reward": "https://github.com/sail-sg/Stable-RL/blob/"
    "c6af1d119c0fe30d16dd9a837d35fdf695acd226/verl/utils/reward_score/math_dapo.py",
}
SOURCES = (
    {
        "dataset": "BytedTsinghua-SIA/DAPO-Math-17k",
        "revision": "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
        "file": "data/dapo-math-17k.parquet",
        "sha256": "534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941",
        "config": "default", "split": "train", "output": "train",
        "schema": "dapo-prompt-reward-model-v1", "rows": 1791700,
    },
    {
        "dataset": "BytedTsinghua-SIA/AIME-2024",
        "revision": "aa49075e24ad594b79fdf0bdcefa735c2181be67",
        "file": "data/aime-2024.parquet",
        "sha256": "12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7",
        "config": "default", "split": "train", "output": "aime2024",
        "schema": "dapo-raw-problem-reward-model-v1", "rows": 960,
    },
    {
        "dataset": "opencompass/AIME2025",
        "revision": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
        "file": "aime2025-I.jsonl",
        "sha256": "b91b3c96f05d9635d2a0692b124ebe023c1ff59cb19c074275e6c4b349d0659e",
        "config": "AIME2025-I", "split": "test", "output": "aime2025",
        "schema": "opencompass-question-answer-v1", "rows": 15,
    },
    {
        "dataset": "opencompass/AIME2025",
        "revision": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
        "file": "aime2025-II.jsonl",
        "sha256": "16a2dcfbbf9db1b11f8a69a3ba5e4cac73e3641b19a37e2307e9c12240bbed5e",
        "config": "AIME2025-II", "split": "test", "output": "aime2025",
        "schema": "opencompass-question-answer-v1", "rows": 15,
    },
)
PROMPT = r"Solve the math problem step by step. Put the final integer answer in \boxed{}."
_PREFIX = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n"
)
_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
_OUTPUTS = ("train", "aime2024", "aime2025")


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("Expected an integer answer")
    if not re.fullmatch(r"[+-]?[0-9]+", str(value).strip()):
        raise ValueError(f"Invalid integer answer: {value!r}")
    return int(value)


def _boxed_integer(text):
    text = text.rsplit("</think>", 1)[-1]
    if "<think>" in text:
        return None
    index = text.rfind(r"\boxed")
    if index < 0:
        return None
    match = re.match(r"\\boxed\s*\{\s*([+-]?[0-9]+)\s*\}", text[index:])
    if match is None:
        return None
    try:
        return _integer(match[1])
    except ValueError:
        return None


def reward(text, answer):
    """DPPO's +1/-1 scale, with exact numeric equality on the last integer box."""
    expected = _integer(answer)
    return 1.0 if _boxed_integer(text) == expected else -1.0


def prompt_tokens(tokenizer, question):
    """Use Qwen3's own template, retaining its default thinking mode."""
    _normalize_question(question)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question.strip() + "\n\n" + PROMPT}],
        tokenize=True,
        add_generation_prompt=True,
    )


def _normalize_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a nonempty string")
    return " ".join(unicodedata.normalize("NFKC", question).split())


def load_records(path):
    """Read prepared JSONL, rejecting empty data, duplicate IDs and invalid labels."""
    with Path(path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    ids = set()
    for row in records:
        if not isinstance(row, dict) or not {"id", "question", "answer"} <= row.keys():
            raise ValueError("Records require id, question and answer")
        identity = row["id"]
        if not isinstance(identity, str) or not identity.strip() or identity in ids:
            raise ValueError("Record IDs must be nonempty and unique")
        ids.add(identity)
        _normalize_question(row["question"])
        _integer(row["answer"])
    if not records:
        raise ValueError("Dataset must be nonempty")
    return records


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(source):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=source["dataset"], repo_type="dataset",
        filename=source["file"], revision=source["revision"],
    ))


def _source_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _record(source, row, index):
    if source["schema"] == "opencompass-question-answer-v1":
        question = row["question"]
        # AIME2025-II problem 5 has a degree suffix in the pinned source.
        answer = re.sub(r"\^\\circ$", "", row["answer"])
        identity = f"{source['config']}/{index + 1}"
    else:
        prompt = row["prompt"]
        if len(prompt) != 1 or prompt[0]["role"] != "user":
            raise ValueError("Unexpected DAPO prompt schema")
        content = prompt[0]["content"]
        if not content.startswith(_PREFIX) or not content.endswith(_SUFFIX):
            raise ValueError("Unexpected DAPO instruction wrapper")
        question = content[len(_PREFIX):-len(_SUFFIX)]
        if source["output"] == "aime2024":
            raw = row["extra_info"]["raw_problem"]
            if _normalize_question(raw) != _normalize_question(question):
                raise ValueError("AIME2024 raw_problem disagrees with its prompt")
            question = raw
        answer = row["reward_model"]["ground_truth"]
        identity = f"{source['output']}/{row['extra_info']['index']}"
    _normalize_question(question)
    answer = _integer(answer)
    if source["output"] != "train" and not 0 <= answer <= 999:
        raise ValueError("AIME answers must be integers in [0, 999]")
    return {"id": identity, "question": question.strip(), "answer": answer}


def prepare(outputroot=DATA_ROOT):
    """Download pinned source files; return the manifest without overwriting data."""
    root = Path(outputroot)
    spec = {
        "schema_version": 1, "sources": list(SOURCES), "upstream": UPSTREAM,
        "prompt": PROMPT, "model": "Qwen/Qwen3-1.7B", "thinking": "template-default",
        "reward": "last-boxed-integer-exact:+1/-1:v1",
        "normalization": "NFKC-whitespace-case-sensitive:v1",
        "deduplication": "train-source-id;eval-question;remove-eval-from-train:v1",
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("spec") != spec or set(manifest.get("files", {})) != {
            f"{name}.jsonl" for name in _OUTPUTS
        }:
            raise FileExistsError("Data manifest differs; use a new output directory")
        for filename, info in manifest["files"].items():
            path = root / filename
            if not path.is_file() or _sha256(path) != info["sha256"]:
                raise FileExistsError(f"Prepared data missing or modified: {path}")
            if len(load_records(path)) != info["rows"]:
                raise FileExistsError(f"Prepared row count differs: {path}")
        return manifest
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError("Output must be empty or contain a matching manifest")

    records = {name: {} for name in _OUTPUTS}
    counts = {name: {"raw": 0, "duplicates_removed": 0} for name in _OUTPUTS}
    for source in SOURCES:
        path = _download(source)
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch: {source['dataset']}/{source['file']}")
        name = source["output"]
        count = 0
        for index, row in enumerate(_source_rows(path)):
            count += 1
            record = _record(source, row, index)
            question = _normalize_question(record["question"])
            key = record["id"] if name == "train" else question
            previous = records[name].get(key)
            if previous is not None:
                if (previous["answer"] != record["answer"]
                        or _normalize_question(previous["question"]) != question):
                    raise ValueError(f"Conflicting duplicate record: {record['id']}")
                counts[name]["duplicates_removed"] += 1
            else:
                records[name][key] = record
        if count != source["rows"]:
            raise ValueError(f"Unexpected source row count: {source['file']}: {count}")
        counts[name]["raw"] += count

    for name in ("aime2024", "aime2025"):
        if len(records[name]) != 30:
            raise ValueError(f"{name} must contain all 30 unique questions")
    evaluation = set(records["aime2024"]) | set(records["aime2025"])
    overlap = [key for key, row in records["train"].items()
               if _normalize_question(row["question"]) in evaluation]
    counts["train"]["evaluation_overlap_removed"] = len(overlap)
    for key in overlap:
        del records["train"][key]
    questions = {}
    for row in records["train"].values():
        questions.setdefault(_normalize_question(row["question"]), set()).add(row["answer"])
    counts["train"]["unique_questions"] = len(questions)
    counts["train"]["conflicting_answer_questions"] = sum(len(a) > 1 for a in questions.values())
    for name, split in records.items():
        counts[name]["kept"] = len(split)
        if not split or len({row["id"] for row in split.values()}) != len(split):
            raise ValueError(f"Empty split or nonunique IDs: {name}")

    root.mkdir(parents=True, exist_ok=True)
    manifest = {"spec": spec, "counts": counts, "files": {}}
    for name in _OUTPUTS:
        path = root / f"{name}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in records[name].values():
                stream.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
        manifest["files"][path.name] = {"sha256": _sha256(path), "rows": len(records[name])}
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    manifest = prepare(args.output)
    print(json.dumps(manifest["counts"], sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
