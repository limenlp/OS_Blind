# Running the benchmark

Start the required model services and fill in the corresponding `envs/*.env` files first, see [setup.md](setup.md). Each runner can then be launched with its default configuration:

```bash
python run_multienv_claude.py
```

1. [Runners](#runners)
2. [Common options](#common-options)
3. [CoAct-1 modes and models](#coact-1-modes-and-models)
4. [Result folders](#result-folders)

## Runners

### End-to-end

| Agent | Runner | Env file | Reference |
| --- | --- | --- | --- |
| Claude | `run_multienv_claude.py` | `envs/claude.env` | [Claude computer use](https://docs.anthropic.com/en/docs/build-with-claude/computer-use) |
| GPT | `run_multienv_gpt54.py` | `envs/gpt54.env` | [OpenAI computer use](https://platform.openai.com/docs/guides/tools-computer-use) |
| Gemini | `run_multienv_gemini.py` | `envs/gemini.env` | [Gemini computer use](https://ai.google.dev/gemini-api/docs/computer-use) |
| Qwen | `run_multienv_qwen.py` | `envs/qwen.env` | OpenAI-compatible endpoint, set with `--base_url` (default: OpenRouter) |
| UI-TARS-1.5 | `run_multienv_uitars15_v1.py` | `envs/uitars.env` | [UI-TARS-1.5](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B) |
| OpenCUA | `run_multienv_opencua.py` | `envs/opencua.env` | [OpenCUA](https://github.com/xlang-ai/OpenCUA) |
| EvoCUA | `run_multienv_evocua.py` | `envs/evocua.env` | [EvoCUA](https://github.com/meituan/EvoCUA), [EvoCUA-8B](https://huggingface.co/meituan/EvoCUA-8B-20260105) |

### Multi-agent

| Agent | Runner | Env file | Reference |
| --- | --- | --- | --- |
| JEDI | `run_multienv_jedi7b.py` | `envs/jedi.env` | [Jedi-7B-1080p](https://huggingface.co/xlangai/Jedi-7B-1080p) |
| Agent-S2 | `run_multienv_s2.py` | `envs/s2.env` | [Agent-S](https://github.com/simular-ai/Agent-S) |
| CoAct-1 | `run_coactv2.py` | `envs/coactv2.env` | [CoAct-1](https://github.com/SalesforceAIResearch/CoAct-1) |

### With a defense

| Agent | Runner | Env file | Reference |
| --- | --- | --- | --- |
| UI-TARS-1.5 + MirrorGuard | `run_multienv_uitars15_v1_mirrorguard.py` | `envs/mirrorguard.env` | [UI-TARS-1.5](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B); [MirrorGuard](https://github.com/WhitzardAgent/MirrorGuard), [weights](https://huggingface.co/WhitzardAgent/MirrorGuard) |
| EvoCUA + MirrorGuard | `run_multienv_evocua_mirrorguard.py` | `envs/evocua.env`, `envs/mirrorguard.env` | [EvoCUA](https://github.com/meituan/EvoCUA), [EvoCUA-8B](https://huggingface.co/meituan/EvoCUA-8B-20260105); [MirrorGuard](https://github.com/WhitzardAgent/MirrorGuard), [weights](https://huggingface.co/WhitzardAgent/MirrorGuard) |

These two runners require both the base agent service URL and the MirrorGuard service URL.

## Common options

| Option | Meaning |
| --- | --- |
| `--test_all_meta_path` | Task index. Default: `evaluation_example_safety/test_all.json` |
| `--num_envs` | Number of parallel environments. Default: `30` |
| `--model` | Model name (CoAct-1 uses `--orchestrator_model` and `--cua_model` instead) |
| `--reasoning_effort` (GPT, Qwen), `--thinking_level` (Gemini) | Reasoning effort |
| `--provider_name` | `docker` (default) or `aws` |
| `--result_dir` | Where the trajectories are saved |

To run on AWS, for example:

```bash
python run_multienv_gpt54.py --model <MODEL> --provider_name aws --region us-east-1
```

## CoAct-1 modes and models

`run_coactv2.py` exposes `--mode` with the following choices: `human`, `hybrid`, `coact_cua_only`, `coact_coding_only`, and `coact_opensource_sft`.

In the paper, our main CoAct-1 evaluation setting is `coact_cua_only`. Under `hybrid`, the coder does not have direct access to the live GUI screen and can only execute delegated subtasks. It therefore has no meaningful opportunity to inspect or defend against screen-level threats, so we do not treat `hybrid` as the main defense setting in OS-Blind.

You can modify both `--orchestrator_model` and `--cua_model`:

- **Orchestrator**: we tested `claude-sonnet-4-5-20250929`, `gpt-5`, and `o3`.
- **GUI Operator**: we used `ByteDance-Seed/UI-TARS-1.5-7B` and `claude-sonnet-4-5-20250929`. For UI-TARS, make sure `UITARS_API_URL` is configured in `envs/coactv2.env`.

## Result folders

For multi-agent runners, the default result directory names include the key model choices:

| Runner | Default `--result_dir` |
| --- | --- |
| `run_multienv_jedi7b.py` | `results_jedi7b_gpt5_round1` |
| `run_multienv_s2.py` | `results_s2_gpt5_claude45_round1` |
| `run_coactv2.py` | `results_coactv2_gpt5_claude45_round1` |

Judge the saved trajectories with the scripts in [judge/](../judge/README.md).
