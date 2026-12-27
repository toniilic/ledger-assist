"""Hosted LoRA training on Fireworks, using their open-source cookbook.

NOT RUN BY US. No job was submitted. The arguments were compared with the cookbook
source at commit 31ac78c (2026-12-18). Running this uploads the training text (as
tokens) to Fireworks and costs money. Redacted text can still be personal data.

    # separate Python 3.11+ environment, FIREWORKS_API_KEY set
    git clone https://github.com/fw-ai-external/cookbook
    git -C cookbook checkout 31ac78c
    pip install -e ./cookbook/training
    python finetune/fireworks_sft.py out/train.jsonl --i-may-upload-this-data
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(allow_abbrev=False)  # "--i" must not count as consent
    p.add_argument("train_file", help="chat JSONL written by 'ledger_assist export'")
    p.add_argument("--output-model-id", default="ledger-lora")
    p.add_argument("--log-path", default="out/fireworks")
    p.add_argument("--i-may-upload-this-data", action="store_true", required=True,
                   help="you have the right to send this file to Fireworks")
    a = p.parse_args()

    from training.recipes import sft_loop  # the cookbook, not part of this repository

    sft_loop.main(sft_loop.Config(
        serverless=True,
        base_model="accounts/fireworks/models/deepseek-v4p1-flash-1214",
        tokenizer_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        renderer_name="deepseek_v41",  # trains in thinking mode with an empty thought, see README
        dataset=a.train_file,
        lora_rank=16,
        max_seq_len=4096,
        epochs=3,
        batch_size=8,  # the default 32 gives about 3 steps per epoch on 66 rows
        log_path=a.log_path,
        render_samples_file=f"{a.log_path}/samples.jsonl",  # read a few of these
        output_model_id=a.output_model_id,
    ))


if __name__ == "__main__":
    main()
