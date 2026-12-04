"""Prepare veRL Parquet files and the Qwen output adapter on CPU."""

import argparse
from pathlib import Path


def math_data(directory):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed

    source = "EleutherAI/hendrycks_math"
    rev = "21a5633873b6a120296cce3e2df9d5550074f4a3"
    validation = load_dataset("HuggingFaceH4/MATH-500", split="test",
                              revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
    train = []
    for subject in ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus"):
        path = hf_hub_download(source, f"{subject}/train-00000-of-00001.parquet", repo_type="dataset", revision=rev)
        rows = pq.read_table(path, columns=["problem", "solution"], filters=[("level", "in", ["Level 3", "Level 4", "Level 5"])])
        for row in rows.to_pylist():
            train.append((row["problem"], remove_boxed(last_boxed_only_string(row["solution"]))))
    test = [(row["problem"], row["answer"]) for row in validation]
    if len(train) != 5586 or len(test) != 500 or set(p for p, _ in train) & set(p for p, _ in test):
        raise ValueError("Unexpected MATH split size or overlap")
    directory.mkdir(exist_ok=True, parents=True)
    for name, examples in [("train", train), ("math500", test)]:
        records = [
            {"prompt": [{"role": "user", "content": p + r" Give your final answer in \boxed{}."}],
             "data_source": "lighteval/MATH", "ability": "math",
             "reward_model": {"style": "rule", "ground_truth": a}, "extra_info": {"index": i}}
            for i, (p, a) in enumerate(examples)
        ]
        pq.write_table(pa.Table.from_pylist(records), directory / f"{name}.parquet")


def prepare_head(model, tokenizer, directory):
    import torch
    from .model import create_adapter

    # Store an identical but untied base: updating the output must not change input embeddings.
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    model.save_pretrained(directory / "base")
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}{{ '\\n\\nSolution:\\n' }}"
    tokenizer.save_pretrained(directory / "base")
    adapter, features = create_adapter(model)
    adapter.save_pretrained(directory / "adapter", save_embedding_layers=False)
    torch.save(features, directory / "features.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    math_data(args.directory)
    if not args.data_only:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = "Qwen/Qwen3-1.7B-Base"
        revision = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
        prepare_head(AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=torch.bfloat16),
                     AutoTokenizer.from_pretrained(model, revision=revision), args.directory)


if __name__ == "__main__":
    main()
