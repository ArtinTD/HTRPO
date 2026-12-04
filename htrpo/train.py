"""Load the pilot inputs and run veRL."""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
from datasets import concatenate_datasets, load_dataset
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf


def math_split(training):
    from verl.utils.reward_score.math_reward import last_boxed_only_string, remove_boxed

    if training:
        subjects = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                    "number_theory", "prealgebra", "precalculus")
        rows = concatenate_datasets([
            load_dataset("EleutherAI/hendrycks_math", subject, split="train",
                         revision="21a5633873b6a120296cce3e2df9d5550074f4a3")
            for subject in subjects
        ]).filter(lambda row: row["level"] in {"Level 3", "Level 4", "Level 5"})
    else:
        rows = load_dataset("HuggingFaceH4/MATH-500", split="test",
                            revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")

    def format_row(row, index):
        answer = remove_boxed(last_boxed_only_string(row["solution"])) if training else row["answer"]
        return {"prompt": [{"role": "user", "content": row["problem"] + r" Give your final answer in \boxed{}."}],
                "data_source": "lighteval/MATH", "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": answer}, "extra_info": {"index": index}}

    if len(rows) != (5586 if training else 500):
        raise ValueError("Unexpected number of MATH problems in the pinned split")
    return rows.map(format_row, with_indices=True, remove_columns=rows.column_names)


def load_inputs(config):
    for path, training in ((Path(config.data.train_files), True), (Path(config.data.val_files), False)):
        if not path.is_file():
            rows = math_split(training)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                output = Path(tmp) / path.name
                rows.to_parquet(str(output))
                output.replace(path)

    model = config.actor_rollout_ref.model
    if not Path(model.path).is_dir():
        model.path = snapshot_download(model.path, revision=config.model_revision)


@hydra.main(config_path="../config", config_name="ours", version_base=None)
def main(config):
    from verl.trainer.main_ppo import main as train

    load_inputs(config)
    # veRL copies ray_kwargs out of the config without resolving it, so resolve interpolations first.
    OmegaConf.resolve(config)
    train(config)


if __name__ == "__main__":
    main()
