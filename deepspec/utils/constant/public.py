import os

## cache dir
CACHE_DIR = os.path.expanduser("~/.cache/deepspec")

## model_name_or_path
QWEN_3_4B = "Qwen/Qwen3-4B"
QWEN_3_8B = "Qwen/Qwen3-8B"
QWEN_3_14B = "Qwen/Qwen3-14B"
QWEN_3_8_27B = "Qwen/Qwen3.8-27B"
QWEN_3_8_27B_DFLASH2 = "incoai/Qwen3.8-27B-DFlash2"
GEMMA_4_12B = "google/gemma-4-12B-it"
BASE_TB_DIR = os.path.expanduser("~/tensorboard")
BASE_CKPT_DIR = os.path.expanduser("~/checkpoints")

## online training data
PERFECTBLEND_TRAIN_JSONL = "processed_data/train.jsonl"
PERFECTBLEND_4K_TRAIN_JSONL = "processed_data/4k/train.jsonl"

## auto eval
auto_eval_command = None
