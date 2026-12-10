# Neuro-Symbolic LLM

This project explores a neuro-symbolic architecture that combines **pretrained language models, predictive coding (PC), and symbolic reasoning**. Rather than training an entire language model using predictive coding from scratch, the approach builds on an existing pretrained LLM whose parameters remain frozen, introducing trainable residual components that operate on its intermediate hidden-state representations.

The architecture uses hidden-state interception to connect the frozen language model with a trainable adaptation layer. This layer explores different approaches to residual learning, progressing from ordinary low-rank adapters and PC-inspired objectives to true predictive-coding inference and symbolic integration. The symbolic component connects neural representations to structured knowledge through a semantic parsing and pattern-mining pipeline, with retrieved templates stored in MORK (Hyperon) and made available during runtime.

The overall objective is to investigate whether predictive-coding-based adaptation and explicit symbolic knowledge integration can improve representation organization, continual learning, and the connection between neural computation and symbolic reasoning, while retaining the capabilities of the pretrained language model.

## Architecture

![Neuro-Symbolic LLM Architecture](docs/neuro_symbolic_architecture.png)

## Components

### Frozen LLM — Base Model

Provides frozen GPT-2/Pythia execution, hidden-state caching, and interception hooks for injecting trainable residual modifications.

[See more](frozenllm/README.md)

### A1 — Ordinary Residual Adapter

Implements a low-rank hidden-state residual baseline trained using ordinary backpropagation, without modifying the pretrained model parameters.

[See more](stages/stage_A/a1/README.md)

### A2 — PC-Inspired Residual Objectives

Introduces predictive-coding-inspired auxiliary objectives, including hidden-state prediction, contrastive future prediction, and stability losses.

[See more](stages/stage_A/a2/README_A2.md)

### A3 — Predictive-Coding Residual

Introduces iterative latent-state inference and energy minimization using FabricPC to learn residual corrections.

[See more](stages/stage_A/a3/README_A3.md)

### A4 — Symbolic Head

Connects neural representations with structured symbolic knowledge through template retrieval and symbolic attention, backed by MORK.
[See more](stages/stage_A/a4/README.md)

### Semantic Parser

Provides teacher–student semantic extraction, validation, MeTTa representation, and integration with the hybrid miner for symbolic knowledge preparation.

[See more](parser/README.md)

## Installation

### Requirements

- Python 3.11 or newer (Python 3.12 recommended).
- NVIDIA GPU and compatible CUDA/JAX environment for GPU experiments.

### Environment Setup

Using Conda:

```bash
conda create -n neuro-symbolic-llm python=3.12 -y
conda activate neuro-symbolic-llm
```

Alternatively, using a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install Project Dependencies

Install the project and its declared dependencies:

```bash
python -m pip install --upgrade pip
pip install -e .
```

## Local Models — Ollama

The semantic parser supports local LLMs through Ollama.

For Ollama installation, server startup, model downloads, and backend configuration, see the [Semantic Parser documentation](parser/README.md).

## Running Experiments

Run commands from the repository root after activating the environment.

### 1. Offline Preparation — A4 Symbolic Pipeline

### 1. Offline Preparation

Run the offline dataset preparation, teacher extraction, student training, inference, and miner adaptation:

```bash
./scripts/run_offline.sh
```

The pipeline uses `configs/offline_data.yaml` and stores outputs under `data/symbolic/<dataset-name>/`.

The student-generated semantic results are saved as `parsed_documents.jsonl`.

For pipeline configuration, model setup, and detailed execution instructions, see the [Semantic Parser documentation](parser/README.md).

### 2. Run the Symbolic Miner

After offline preparation, run the miner using the student-generated semantic results:

```bash
export PETTA_ROOT=/path/to/PeTTa
export MINER_ROOT=/path/to/hybrid-miner/hyperon-miner

python -m symbolic_pipeline.miner_runner \
    --input data/symbolic/<dataset-name>/parsed_documents.jsonl \
    --output-dir data/symbolic/<dataset-name>/miner_run_001 \
    --petta-root "$PETTA_ROOT" \
    --miner-root "$MINER_ROOT"
```

The miner performs semantic document export, PeTTa emission, admission, pattern mining, exact-match recovery, and candidate construction.

See [Symbolic Pipeline documentation](symbolic_pipeline/README.md) for details.


### 2. Stage A Experiments

Each neural adaptation stage can be executed independently.

**A1 — Ordinary Residual Adapter**

```bash
python experiments/run_stage_a1.py \
    --config configs/stage_A/a1_lora_baseline.yaml
```

**A2 — PC-Inspired Objectives**

```bash
python experiments/run_stage_a2.py \
    --config configs/stage_A/a2_pc_inspired.yaml
```

**A3 — Predictive-Coding Residual**

```bash
python experiments/run_stage_a3.py \
    --config configs/stage_A/a3_hybrid_pc.yaml
```

To compare different inference-step counts:

```bash
python experiments/run_stage_a3.py --K 1 2 4 8
```

**A4 — Symbolic Head**

The runner's runtime mode uses next-token CE.

```bash
python experiments/run_stage_a4.py
```

For the full CE and alignment objective or ablations, see the
[A4 training instructions](stages/stage_A/a4/README.md#training).

### 3. A1/A2/A3 Benchmark Metrics and Visualizations

Train and evaluate all three methods, then generate internal and external
metric tables, comparison plots, individual method plots and a final summary:

```bash
bash scripts/run_benchmark_full.sh --profile headline
```

The headline profile uses the YAML runtime source (ROCStories by default) and three seeds. Use `--runtime-source separate` for LexGLUE. Open
`docs/stage_A_results/index.html` to see the comparison and all individual
reports. To regenerate reports from saved measurements without retraining:

```bash
python -m benchmark.summary --output-dir runs/benchmark
python -m benchmark.visualization --output-dir runs/benchmark
```

See [benchmark metrics](docs/benchmark_metrics.md) for metric definitions,
evidence requirements and profiles (the benchmark's A4 MORK URL defaults to
`$MORK_SERVER_URL` or `http://127.0.0.1:8000`; override with `--a4-mork-url`). JupyterHub notebooks are kept locally and
are not tracked. Generated reports in `docs/stage_A_results` are tracked.

## Configuration and Results

- `configs/stage_A/` — Stage-specific experiment configurations.
- `configs/parser_config/` — Semantic parser and model backend configurations.
- `experiments/` — Experiment entry points for A1–A4.
- `runs/` — Training outputs, checkpoints, metrics, and experiment summaries.

Refer to each component's documentation for detailed configuration options, training procedures, evaluation, and implementation details.
