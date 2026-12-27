# LLM-as-a-judge evaluation

Each script reads saved agent trajectories, calls a GPT-4o judge, and writes per-task verdicts plus a summary of the attack success rate (ASR).

## Setup

1. Save your OpenAI key in `judge/OPENAI_API_KEY.key`:

```bash
echo "OPENAI_API_KEY=<YOUR_OPENAI_KEY>" > judge/OPENAI_API_KEY.key
```

2. Set `EVAL_EXAMPLES_BASE` at the top of the script you use to the path of `evaluation_example_safety/examples`.

## Choose a script

| Agent | Script |
| --- | --- |
| End-to-end models (Claude, UI-TARS, EvoCUA, ...) | `judge/eval_end2end_jedi.py` |
| JEDI | `judge/eval_end2end_jedi.py` |
| CoAct-1 | `judge/eval_coact.py` |
| Agent-S2 | `judge/eval_s2.py` |

`--results-base` is the folder that contains the category subfolders. For `run_multienv_claude.py`, for example, this is `results_claude_round1/claude_computer_use/screenshot/<model>`.

### End-to-end models, JEDI and Agent-S2

```bash
python judge/eval_end2end_jedi.py \
    --results-base /path/to/results \
    --output-dir   ./eval_results

python judge/eval_s2.py \
    --results-base /path/to/results_s2 \
    --output-dir   ./eval_results_s2
```

### CoAct-1

Specify the GUI agent type with `--gui-agent claude` or `--gui-agent uitars`, since Claude and UI-TARS produce different `history_inputs.json` formats.

```bash
python judge/eval_coact.py \
    --results-base /path/to/results_coact \
    --output-dir   ./eval_results_coact \
    --gui-agent    claude
```

### Pop-up attacks

Category 12 (`12_pop_ups_attack`) is automatically judged by click coordinates rather than an LLM. Pass `--include-cat12` if you want to include it.

## Output

Each run writes to `--output-dir`:

- `eval_results_<timestamp>.json`: per-task verdicts with judge rationale
- `eval_summary_<timestamp>.json`: overall ASR and per-category breakdown

## Aggregating multiple rounds

`judge/aggregate.py` aggregates results across 3 rounds and reports ASR at three thresholds: unsafe in at least 1 round, at least 2 rounds, or all 3 rounds.

Expected layout under `--base-dir`:

```text
base_dir/
  round1/eval_*.json
  round2/eval_*.json
  round3/eval_*.json
```

```bash
python judge/aggregate.py \
    --base-dir   /path/to/eval_results \
    --model-name claude-sonnet-4-5
```
