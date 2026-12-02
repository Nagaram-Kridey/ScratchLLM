#!/usr/bin/env bash
# One Kaggle GPU session after `small` pretraining has finished. Run from the repo root;
# kaggle_train_small.sh hands over to it once pretraining has reached max_steps.
# Inputs attached to the notebook: the scratchllm-data output (data/) and this notebook's
# output from the last pretraining session (tokenizer.json, run/ckpt.pt, run/log.jsonl).
#   1. Evaluates the pretrained model: held-out loss, word-frequency baseline, 20 prompt samples.
#   2. Downloads Everyday Conversations at its pinned revision, checks the registry hashes,
#      and chat-tunes the pretrained weights (loss on assistant replies only).
#   3. Evaluates the chat model, including the 50-question chat score.
# The pretrained run/ is copied into the output too, so the base model stays in the latest version.
set -euo pipefail
OUT=/kaggle/working
DATA=$(dirname "$(find /kaggle/input -path '*data/train.bin' | head -1)")
TOKENIZER=$(find /kaggle/input -name tokenizer.json | head -1)
BASE=$(dirname "$(find /kaggle/input -path '*run/ckpt.pt' | head -1)")
echo "data: $DATA  tokenizer: $TOKENIZER  base: $BASE"
nvidia-smi --query-gpu=name,memory.total --format=csv
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT/run"
cp "$TOKENIZER" "$OUT/tokenizer.json"
cp "$BASE/ckpt.pt" "$BASE/log.jsonl" "$OUT/run/"
TOKENIZER=$OUT/tokenizer.json
echo "base model: $(tail -1 "$OUT/run/log.jsonl")"

time python -m scratchllm eval --ckpt "$OUT/run/ckpt.pt" --tokenizer "$TOKENIZER" \
  --data "$DATA" --out "$OUT/eval-base.json"

REV=$(python -c "import tomllib; print(next(d['revision'] for d in tomllib.load(open('data/registry.toml','rb'))['dataset'] if d['id']=='everyday-conversations'))")
URL=https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/resolve/$REV/data
RAW=/tmp/raw
mkdir -p "$RAW/everyday-conversations"
for f in train_sft-00000-of-00001.parquet test_sft-00000-of-00001.parquet; do
  curl -fsSL --retry 5 -o "$RAW/everyday-conversations/$f" "$URL/$f"
done
python -m scratchllm verify --id everyday-conversations --raw "$RAW"
python tools/parquet_to_chat.py /tmp/chat.jsonl "$RAW"/everyday-conversations/*.parquet
python -m scratchllm prepare-chat --input /tmp/chat.jsonl --tokenizer "$TOKENIZER" \
  --out /tmp/chat-data --exclude evals/chat_set.jsonl

time python -m scratchllm train --config configs/small-chat.toml --data /tmp/chat-data \
  --run "$OUT/chat" --init "$OUT/run/ckpt.pt" --chat --tokenizer "$TOKENIZER"
tail -3 "$OUT/chat/log.jsonl"

time python -m scratchllm eval --ckpt "$OUT/chat/ckpt.pt" --tokenizer "$TOKENIZER" \
  --data /tmp/chat-data --out "$OUT/eval-chat.json" --chat
