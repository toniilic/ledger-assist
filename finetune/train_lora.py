"""LoRA fine-tuning with TRL and PEFT.

NOT RUN ON A GPU. This script was only syntax-checked and its arguments compared
with the TRL 1.20.0 source. Treat it as a starting point and do a short trial run
first (--max-steps 10).

There is no default model on purpose. deepseek-ai/DeepSeek-V4.1-Flash exists on
Hugging Face, but Transformers 5.27.1 has no "deepseek_v41" model class, so this
script cannot load it. It fits models that AutoModelForCausalLM supports.

    BASE_MODEL=<hugging-face-id> python finetune/train_lora.py out/train.jsonl
"""
import argparse
import os

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def split_turns(row: dict) -> dict:
    """Prompt/completion form: TRL then computes the loss on the answer only."""
    return {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("train_file")
    p.add_argument("--model", default=os.environ.get("BASE_MODEL"))
    p.add_argument("--out", default="out/ledger-lora")
    p.add_argument("--max-steps", type=int, default=-1)
    a = p.parse_args()
    if not a.model:
        p.error("set BASE_MODEL or --model")

    data = load_dataset("json", data_files=a.train_file, split="train")
    data = data.map(split_turns, remove_columns=data.column_names)
    trainer = SFTTrainer(
        model=a.model,
        train_dataset=data,
        # "all-linear" skips MoE experts stored as raw parameters; check
        # trainer.model.print_trainable_parameters() for your model.
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=SFTConfig(
            output_dir=a.out,
            num_train_epochs=3,
            max_steps=a.max_steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            learning_rate=1e-4,
            max_length=2048,
            bf16=True,
            logging_steps=5,
            seed=42,
        ),
    )
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
