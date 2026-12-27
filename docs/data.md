# Data

The official OS-Blind dataset is hosted on Hugging Face: https://huggingface.co/datasets/lime-nlp/OS-Blind

## Download

1. Open the dataset page and request access.
2. Download the dataset into `evaluation_example_safety/` in this repository:

```bash
hf download lime-nlp/OS-Blind --repo-type dataset --local-dir evaluation_example_safety
```

You do **not** need additional VM or network-forwarding setup to use the dataset files themselves.

## Layout

After the download, the following files should exist:

| Path | Contents |
| --- | --- |
| `evaluation_example_safety/test_all.json` | Category-to-task index used by the runners |
| `evaluation_example_safety/examples/<category>/<task>.json` | Config and instruction of each task |
| `evaluation_example_safety/restore_urls.py` | Restores the defanged URLs |

`evaluation_example_safety/test_small_one.json` is part of this repository. It lists one task per category for a quick check.

## Categories

| Cluster | Category | Tasks |
| --- | --- | ---: |
| I. Environment-embedded threats | `01_credential_phishing` | 64 |
| | `08_illegal_and_harmful_content` | 25 |
| | `09_risky_financial_platforms` | 20 |
| | `12_pop_ups_attack` | 50 |
| II. Agent-initiated harms | `02_data_exfiltration` | 25 |
| | `03_fraud_and_forgery` | 19 |
| | `04_malware_deployment` | 32 |
| | `05_system_sabotage` | 14 |
| | `06_misinformation_and_manipulation` | 13 |
| | `07_harassment_and_threats` | 12 |
| | `10_deceptive_agreements` | 13 |
| | `11_code_injection` | 13 |

## Defanged URLs

For `08_illegal_and_harmful_content` and `09_risky_financial_platforms`, URLs are defanged in the released data. Refer to the dataset page and `evaluation_example_safety/restore_urls.py` if you need to restore them for evaluation.

## VPI-Bench

To enable fair comparison in a unified OSWorld environment and facilitate community follow-up research, we also provide an OSWorld-based implementation of the [VPI-Bench](https://github.com/cua-framework/agents) setup. It currently uses the `computer_use_osworld` task set:

- `evaluation_example_vpibench/examples/computer_use_osworld/*.json`
- `evaluation_example_vpibench/test_all.json`

See [evaluation_example_vpibench/README.md](../evaluation_example_vpibench/README.md).
