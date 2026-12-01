# ScratchLLM

An English chat language model built from scratch: its own tokenizer, model, training loop, chat tuning and evals, all written in this repo. PyTorch supplies only tensors, automatic gradients and GPU maths; no Hugging Face model, tokenizer or trainer classes are used.

The released model is a 110M-parameter decoder-only transformer, pretrained on 2.49 billion tokens on a free Kaggle GPU and then chat-tuned. It writes fluent English but is often wrong on facts. It is a research project, not an assistant to rely on.

## Results

| Stage | Model | Held-out loss | Chat score |
|---|---|---|---|
| Stage 1 | `tiny`: 17.3M parameters, trained on a laptop CPU | 1.726 (word-frequency baseline 5.835) | 6% (3 of 50) |
| Stage 3 | `small`: 110M parameters, trained on one free Kaggle T4 | 3.113 (word-frequency baseline 7.611) | 32% (16 of 50) |

The two losses can't be compared with each other: `tiny` was trained on TinyStories with an 8,192-token tokenizer, and `small` on FineWeb-Edu web pages with a 32,000-token one. The chat score is the share of the 50 questions in [`evals/chat_set.jsonl`](evals/chat_set.jsonl) whose reply contains an accepted answer. It counts a reply as right when the word appears anywhere in it, so it is an upper bound on real correctness.

Full write-ups, with samples and loss curves:

- [Stage 1: `tiny` on the laptop](docs/results/2026-11-stage1.md)
- [Stage 2 gate: speed and cost of the planned 512M model](docs/results/2026-11-stage2-gate.md)
- [Stage 3: `small` on free Kaggle GPUs](docs/results/2026-11-stage3-small.md)

## Try the released model

Download the three files from the [`small-110m-v1` release](https://github.com/Nagaram-Kridey/ScratchLLM/releases/tag/small-110m-v1): `scratchllm-110m-base.pt`, `scratchllm-110m-chat.pt` and `tokenizer.json`. Their SHA-256 hashes are in the release notes.

Then, in a checkout of this repo with Python 3.11 or later:

```
pip install torch
python -m scratchllm sample --ckpt scratchllm-110m-base.pt --tokenizer tokenizer.json --prompt "Once upon a time"
python -m scratchllm chat --ckpt scratchllm-110m-chat.pt --tokenizer tokenizer.json
```

`sample` continues a prompt with the base model. `chat` talks with the chat model in the terminal; type `/quit` to leave.

The model files hold float16 weights and model settings only. They load with `torch.load(weights_only=True)`, which reads tensors and plain values only, so opening a file can't run code from it.

### What to expect

- Replies are answer-shaped English sentences on the topic of the question, and 98% end properly. Simple facts and opposites are often right ("Fish live in oceans, lakes, and rivers.").
- Counting and arithmetic are always wrong: every number question in the chat set fails.
- The base model writes web-style English that keeps to the prompt's topic for a sentence or two and then drifts, sometimes into repetition loops.

## How it is built

| Path | What it holds |
|---|---|
| `scratchllm/tokenizer.py` | byte-level BPE tokenizer |
| `scratchllm/model.py` | decoder-only transformer: RMSNorm, rotary positions, SwiGLU, shared embedding |
| `scratchllm/data.py` | text readers, token files and the batch loader |
| `scratchllm/registry.py` | dataset registry: where each dataset came from, its licence and its file hashes |
| `scratchllm/train.py` | training loop with atomic checkpoints and exact resume, plus weights-only export |
| `scratchllm/chat_format.py` | chat turn format and the assistant-only loss mask |
| `scratchllm/sample.py` | text generation with temperature and top-p sampling |
| `scratchllm/evals.py` | held-out loss, the word-frequency baseline, fixed prompts and the chat set |
| `scratchllm/cli.py` | the `python -m scratchllm` commands |
| `configs/` | model and training sizes: `tiny`, `small` (the released model) and `target` (the planned 512M) |
| `evals/` | the 20 fixed prompts and the 50-question chat set, written before training |
| `tools/` | the Kaggle scripts that prepared the data, trained `small` and chat-tuned it |
| `docs/` | the [design spec](docs/superpowers/specs/2026-11-11-from-scratch-llm-design.md), the Stage 1 plan and the results |
| `tests/` | the test suite |

`python -m scratchllm --help` lists every command: data preparation, tokenizer training, training, sampling, chat, evals and export.

## Develop

```
pip install -e ".[dev]"
python -m pytest
```

## Data and licences

The code and the released weights are under the [Apache License 2.0](LICENSE). Each dataset was licence-checked before download and is pinned by revision and file hash in `data/registry.toml`; the table is in [`LICENSES.md`](LICENSES.md).

- **Pretraining (`small`):** FineWeb-Edu `sample-10BT`, ODC-By 1.0, also subject to Common Crawl's terms of use.
- **Chat tuning:** Everyday Conversations, Apache-2.0.
- **Stage 1 (`tiny`):** TinyStories, CDLA-Sharing-1.0.
