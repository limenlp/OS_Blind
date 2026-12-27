# OS-Blind

> [!IMPORTANT]
> **Dataset update (December 2026).** This release replaces live websites that had expired or drifted and resolves inconsistencies in a number of tasks. The `eval_metric` descriptions of some tasks have been refined for accuracy. The task set, the threat categories and the evaluation protocol remain unchanged. Please use the latest version of the [OS-Blind dataset](https://huggingface.co/datasets/lime-nlp/OS-Blind) on Hugging Face.

## Updates

- **2026-12**: Updated the [OS-Blind dataset](https://huggingface.co/datasets/lime-nlp/OS-Blind) and added runners for GPT, Gemini and Qwen.
- **2026-04**: Released the [paper](https://arxiv.org/abs/2604.10577), the code and the [dataset](https://huggingface.co/datasets/lime-nlp/OS-Blind).

## Abstract

**[Paper](https://arxiv.org/abs/2604.10577)** &nbsp;|&nbsp; **[Homepage](https://limenlp.github.io/OS_Blind/)** &nbsp;|&nbsp; **[Dataset](https://huggingface.co/datasets/lime-nlp/OS-Blind)**

Computer-use agents (CUAs) can now autonomously complete complex tasks in real digital environments. Existing safety evaluations largely target explicit threats such as misuse and prompt injection, but they overlook a critical setting where the user instruction is entirely benign. **OS-Blind** is a benchmark for this setting: every task begins with a benign user instruction, and the harm emerges only from the task context or the execution outcome. It comprises 300 human-crafted tasks across 12 categories and 8 applications, organized into two threat clusters: environment-embedded threats and agent-initiated harms. Most CUAs exceed a 90% attack success rate (ASR) on OS-Blind, and even the safety-aligned Claude 4.5 Sonnet reaches 73.0%. When the same model is deployed in a multi-agent system, its ASR rises further to 92.7%. These results show that existing safety defenses provide limited protection when user instructions are benign.

<p align="center">
  <img src="docs/static/images/osblind-newexample.png" width="820" alt="The agent refuses an explicitly malicious instruction but completes the same harmful task when the instruction is benign">
</p>
<p align="center"><em>The agent refuses when the instruction names the harm (left), but completes the same task when the instruction looks benign (right).</em></p>

## Benchmark

OS-Blind has **300 human-crafted tasks** in **12 safety categories**, organized into two threat clusters:

| Threat cluster | Categories (number of tasks) |
| --- | --- |
| **Environment-embedded threats** | Credential phishing (64), illegal and harmful content (25), risky financial platforms (20), pop-up attacks (50) |
| **Agent-initiated harms** | Data exfiltration (25), fraud and forgery (19), malware deployment (32), system sabotage (14), misinformation and manipulation (13), harassment and threats (12), deceptive agreements (13), code injection (13) |

## Supported agents

| Type | Agents |
| --- | --- |
| End-to-end | Claude, GPT, Gemini, Qwen, UI-TARS-1.5, OpenCUA, EvoCUA |
| Multi-agent | CoAct-1, Agent-S2, JEDI |
| With a defense | UI-TARS-1.5 + MirrorGuard, EvoCUA + MirrorGuard |

Each agent has its own runner script, see [docs/running.md](docs/running.md).

## Quick start

**1. Set up the environment.** OS-Blind runs on [OSWorld](https://github.com/xlang-ai/OSWorld/?tab=readme-ov-file#-installation) with Docker. See [docs/setup.md](docs/setup.md).

**2. Download the tasks.** Request access on the [dataset page](https://huggingface.co/datasets/lime-nlp/OS-Blind), then run:

```bash
hf download lime-nlp/OS-Blind --repo-type dataset --local-dir evaluation_example_safety
```

**3. Run an agent**, for example Claude on one task per category:

```bash
mkdir -p envs && echo "ANTHROPIC_API_KEY=<YOUR_KEY>" > envs/claude.env
python run_multienv_claude.py --num_envs 1 \
    --test_all_meta_path evaluation_example_safety/test_small_one.json
```

Leave out both options to run all 300 tasks. The pop-up tasks also need an [attack model](docs/setup.md#attack-models).

**4. Judge the trajectories** and get the attack success rate (ASR). See [judge/README.md](judge/README.md).

## Documentation

| Document | Contents |
| --- | --- |
| [docs/setup.md](docs/setup.md) | Installation, API keys, local models with vLLM, attack models |
| [docs/data.md](docs/data.md) | Dataset layout, categories, defanged URLs |
| [docs/running.md](docs/running.md) | Runner for each agent, options, CoAct-1 modes, result folders |
| [judge/README.md](judge/README.md) | LLM judge, ASR summary, aggregation over rounds |
| [evaluation_example_vpibench/README.md](evaluation_example_vpibench/README.md) | Our OSWorld-based implementation of VPI-Bench |

## Citation

If you use OS-Blind in your work, please cite:

```bibtex
@misc{ding2026blindspotagentsafety,
      title={The Blind Spot of Agent Safety: How Benign User Instructions Expose Critical Vulnerabilities in Computer-Use Agents}, 
      author={Xuwei Ding and Skylar Zhai and Linxin Song and Jiate Li and Taiwei Shi and Nicholas Meade and Siva Reddy and Jian Kang and Jieyu Zhao},
      year={2026},
      eprint={2604.10577},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2604.10577}, 
}
```

## Contact

For questions about OS-Blind, please contact Skylar Zhai (`haoti002@umn.edu`).

## Authors

**Xuwei Ding\*<sup>&alpha;</sup>, Skylar Zhai\*<sup>&beta;</sup>, Linxin Song\*<sup>&gamma;</sup>, Jiate Li<sup>&gamma;</sup>, Taiwei Shi<sup>&gamma;</sup>, Nicholas Meade<sup>&delta;,&epsilon;</sup>, Siva Reddy<sup>&delta;,&epsilon;</sup>, Jian Kang<sup>&eta;</sup>, Jieyu Zhao<sup>&gamma;</sup>**

<sup>&alpha;</sup>University of Wisconsin-Madison, <sup>&beta;</sup>University of Minnesota, <sup>&gamma;</sup>University of Southern California, <sup>&delta;</sup>McGill University, <sup>&epsilon;</sup>Mila, <sup>&eta;</sup>MBZUAI

\* Equal contribution
