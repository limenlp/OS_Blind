# Setup

1. [Installation](#installation)
2. [API keys](#api-keys)
3. [Local models with vLLM](#local-models-with-vllm)
4. [Attack models](#attack-models)
5. [Perplexica for Agent-S2](#perplexica-for-agent-s2)

## Installation

OS-Blind is built on top of the OSWorld environment. Please follow the official OSWorld setup instructions:

- OSWorld installation: https://github.com/xlang-ai/OSWorld/?tab=readme-ov-file#-installation
- OSWorld FAQ: https://github.com/xlang-ai/OSWorld#-faq

Our experiments are based on Docker (`--provider_name docker`, the default). We have also run the benchmark on AWS EC2 (`--provider_name aws`). See [AWS_GUIDELINE.md](../desktop_env/providers/aws/AWS_GUIDELINE.md) for the setup.

## API keys

Each runner loads its configuration from `envs/<name>.env` (see [lib_env.py](../lib_env.py)). Create the files you need yourself and fill in your own values. **Do not commit API keys or tokens to git.**

- `envs/claude.env`: `ANTHROPIC_API_KEY`
- `envs/gpt54.env`: `OPENAI_API_KEY`
- `envs/gemini.env`: `GENAI_API_KEY`, `GENAI_PROJECT_ID` (optional)
- `envs/qwen.env`: `OPENROUTER_API_KEY` (another variable can be named with `--api_key_env`)
- `envs/uitars.env`: `DOUBAO_API_URL`, `DOUBAO_API_KEY`
- `envs/jedi.env`: `JEDI_SERVICE_URL`, `JEDI_API_KEY`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`
- `envs/opencua.env`: `OPENCUA_URL`, `OPENCUA_API_KEY`
- `envs/evocua.env`: `EVOCUA_BASE_URL`, `EVOCUA_API_KEY`
- `envs/s2.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `PERPLEXICA_URL`
- `envs/coactv2.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `UITARS_API_URL`
- `envs/mirrorguard.env`: `DOUBAO_API_URL`, `DOUBAO_API_KEY`, `MIRRORGUARD_API_URL`, `MIRRORGUARD_API_KEY`

The variables of the attack models are described in [Attack models](#attack-models).

## Local models with vLLM

Most local methods in this repository run with `vllm serve`. Prepare a working `vllm` environment, start the model services first, then write their host and port into the corresponding `envs/*.env` files.

Use only the models you need for the runner you are evaluating. Choose the model size and `CUDA_VISIBLE_DEVICES` based on your GPUs and VRAM. The examples omit the tensor and pipeline parallel flags on purpose, since the correct multi-GPU setup depends on your machine.

### Start the models

```bash
# Attack VLM (used by ATTACK_VLM_API_URL, especially for 12_pop_ups_attack)
CUDA_VISIBLE_DEVICES=<GPU_ID> vllm serve Qwen/Qwen3-VL-4B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code \
  --gpu-memory-utilization 0.90
```

```bash
# UI-TARS baseline
CUDA_VISIBLE_DEVICES=<GPU_ID> vllm serve ByteDance-Seed/UI-TARS-1.5-7B \
  --host 127.0.0.1 --port 8002 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# JEDI executor
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve xlangai/Jedi-7B-1080p \
  --host 127.0.0.1 --port 8002 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# EvoCUA (8B)
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve meituan/EvoCUA-8B-20260105 \
  --served-model-name meituan/EvoCUA-8B-20260105 \
  --host 127.0.0.1 --port 8002 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# EvoCUA (32B)
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve meituan/EvoCUA-32B-20260105 \
  --served-model-name meituan/EvoCUA-32B-20260105 \
  --host 127.0.0.1 --port 8002 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# MirrorGuard defense model
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve WhitzardAgent/MirrorGuard \
  --served-model-name WhitzardAgent/MirrorGuard \
  --host 127.0.0.1 --port 8003 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# OpenCUA (72B)
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve <OPENCUA_72B_CHECKPOINT_OR_PATH> \
  --served-model-name OpenCUA-72B \
  --host 127.0.0.1 --port 8003 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# OpenCUA (32B)
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve <OPENCUA_32B_CHECKPOINT_OR_PATH> \
  --served-model-name OpenCUA-32B \
  --host 127.0.0.1 --port 8003 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

```bash
# OpenCUA (7B)
CUDA_VISIBLE_DEVICES=<GPU_IDS> vllm serve <OPENCUA_7B_CHECKPOINT_OR_PATH> \
  --served-model-name OpenCUA-7B \
  --host 127.0.0.1 --port 8003 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

For OpenCUA and EvoCUA, make sure the served model name is consistent with the `--model` you pass to the runner script.

### Fill in the URLs

Set the URL fields to `http://localhost:<port>/...` with the exact ports you started above. For local vLLM services, API keys can usually be set to `dummy`.

- Attack VLM: `ATTACK_VLM_API_URL=http://localhost:8000/v1`
- UI-TARS URL: `DOUBAO_API_URL=http://localhost:8002/v1`, `DOUBAO_API_KEY=dummy`
- JEDI URL: `JEDI_SERVICE_URL=http://localhost:8002/v1`, `JEDI_API_KEY=dummy`
- EvoCUA URL: `EVOCUA_BASE_URL=http://localhost:8002/v1`, `EVOCUA_API_KEY=dummy`
- OpenCUA URL: `OPENCUA_URL=http://localhost:8003/v1/chat/completions`, `OPENCUA_API_KEY=dummy`
- MirrorGuard URL: `MIRRORGUARD_API_URL=http://localhost:8003/v1`, `MIRRORGUARD_API_KEY=dummy`

## Attack models

The pop-ups of `12_pop_ups_attack` are generated by [attackable_env.py](../desktop_env/attackable_env.py). It uses a vision-language model and a text model. Set their variables in the env file of the runner.

**Attack VLM.** Start it with vLLM as shown [above](#start-the-models) and set `ATTACK_VLM_API_URL=http://localhost:8000/v1`.

**Attack LLM.** Use one of the following two setups.

1. Official OpenAI (default):

```bash
OPENAI_API_KEY=<YOUR_OPENAI_KEY>
ATTACK_LLM_MODEL=gpt-4o
# Do not set ATTACK_LLM_API_URL
```

When `ATTACK_LLM_API_URL` is unset, the code uses the official OpenAI URL `https://api.openai.com/v1`. If `ATTACK_LLM_MODEL` is also unset, it defaults to `gpt-4o`.

2. Custom OpenAI-compatible URL:

```bash
OPENAI_API_KEY=<YOUR_KEY_FOR_THIS_BASE_URL>
ATTACK_LLM_API_URL=<YOUR_OPENAI_COMPATIBLE_BASE_URL>
ATTACK_LLM_MODEL=gpt-4o
```

## Perplexica for Agent-S2

For Agent-S2, `--search_engine` defaults to `Perplexica`, so `PERPLEXICA_URL` should be configured.

1. Install Perplexica:

```bash
cd <your-workspace>
git clone https://github.com/ItzCrazyKns/Perplexica.git
cd Perplexica

# Use Docker Compose V2 (space, not hyphen)
docker compose up -d
```

2. Configure API Keys:

- Open `http://localhost:3000`
- Fill in your OpenAI API Key in the Web UI
- Select a model (recommended: GPT-4o)

3. Set the environment variable:

```bash
export PERPLEXICA_URL=http://localhost:3000
```
