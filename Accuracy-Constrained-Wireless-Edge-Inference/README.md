# Accuracy-Constrained Wireless Edge Inference

This repository provides the core algorithms and experimental data for the paper **Accuracy-Constrained Wireless Edge Inference: Stability Region Analysis and Low-Latency Online Scheduling**.

## Features

- **Capacity Analysis:** Computes accuracy-constrained computational capacity and characterizes the joint communication–computation stability region.
- **Online Scheduling:** Implements task-aware OFDMA bandwidth allocation, accuracy-aware model and batch selection, and virtual queue updates.
- **Result Evaluation:** Recomputes key performance metrics and reproduces the experimental figures reported in the paper.

## Quick Start

```bash
pip install -r requirements.txt
python evaluate.py
python plot.py
```

All scripts can be executed on a standard CPU without requiring a GPU.

## Data

- `data/gpu/`: Measured inference performance and classification accuracy of DINOv2 models on an NVIDIA RTX 4090.
- `data/simulation/`: Simulation results, queue traces, and joint capacity tables.
- `data/parameters.json`: System parameters, measurement units, and statistical conventions.
- `data/supplementary.zip`: Detailed per-batch profiling logs and auxiliary tables.

## Codes

This repository currently provides the core algorithms, experimental data, and scripts for result evaluation and figure reproduction.
