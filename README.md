# Multimodal Design-to-Code: An Empirical Study of How MLLMs Digest Design Inputs

This repository contains the experiment code for our empirical study on UI code generation from Figma design metadata.

## Contents

- `src/generation/`: metadata-based generation settings for the baseline and RQs.
- `src/exp_scripts/`: batch experiment runner and evaluation pipeline.
- `src/evaluation/`: visual and quality metrics.
- `src/configs/`: paths, model names, and environment settings.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

Set the API key required by the selected model provider, for example:

```bash
export OPENROUTER_API_KEY=...
```

On Windows PowerShell, use `$env:OPENROUTER_API_KEY="..."`.

## Data

Prepare the Figma2Code dataset according to [xcodemind/Figma2Code](https://huggingface.co/datasets/xcodemind/Figma2Code). Place processed test-split samples under `data/samples_full/` by default. Each sample directory should contain `processed_metadata.json` and a reference screenshot such as `root.png` or `resized_root.png`.

## Run

```bash
python -m src.exp_scripts.run_experiment --model kimi_k2_6 --settings B0 C1 R1 G1 --limit 5
```

Use `--dry-run` for a local smoke test without API calls:

```bash
python -m src.exp_scripts.run_experiment --dry-run --limit 1 --no-eval
```

Outputs are written to `output/experiments/<experiment>__<model>/`, including generated HTML files, rendered screenshots, chat logs, compact JSON files, and `results.csv`.
