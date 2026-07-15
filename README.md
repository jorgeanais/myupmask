# myupmask

A Python implementation of the **UPMASK** algorithm for unsupervised membership assignment in stellar clusters.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)

## What is UPMASK?

UPMASK (**U**nsupervised **P**ipeline for **M**embership **A**ssignment of **S**tell**K**inematics) is an iterative clustering algorithm that identifies spatially significant groups in astronomical data. It combines:

- **Dimensionality reduction** (PCA) to compress feature space
- **Clustering** (KMeans, HDBSCAN) to group similar objects
- **Spatial testing** (Ripley's K function) to assess whether clusters are statistically significant in the sky

The algorithm iteratively removes outliers and refines cluster membership, producing a probability score for each object indicating its likelihood of belonging to a real stellar cluster.

### References

The UPMASK method was introduced by Krone-Martins & Moitinho in:

> **Krone-Martins, A. & Moitinho, A. (2014).** *UPMASK: unsupervised photometric membership assignment in stellar clusters.* A&A, 561, A57.
> [arXiv:1309.4471](https://arxiv.org/abs/1309.4471) | [ADS](https://ui.adsabs.harvard.edu/abs/2014A&A...561A..57K)

This implementation is based on and extends the pyUPMASK Python code from:

> **Pera, M. S., Perren, G. I., Moitinho, A., Navone, H. D., & Vazquez, R. A. (2021).** *pyUPMASK: an improved unsupervised clustering algorithm.* A&A, 650, A109.
> [arXiv:2101.01660](https://arxiv.org/abs/2101.01660) | [ADS](https://ui.adsabs.harvard.edu/abs/2021A&A...650A.109P)

## Features

- **Modular design** — swap out dimensionality reduction, clustering, and spatial test components independently
- **Pluggable algorithms** — supports KMeans and HDBSCAN clustering, PCA dimensionality reduction, and Ripley's K spatial test
- **Protocol-based interfaces** — easy to extend with custom algorithms via Python `Protocol` types
- **Built-in test data** — ship with sample data to try the algorithm immediately
- **Visualization** — generates scatter plots and classification reports
- **Docker support** — run the pipeline in a containerized environment

## Installation

### Prerequisites

- Python 3.11+
- pip

### Local installation

```bash
git clone https://github.com/yourusername/myupmask.git
cd myupmask
pip install -e .
```

### Docker

```bash
docker build -t myupmask .
```

## Quick Start

Run the full pipeline on the built-in test data:

```bash
python main.py
```

This loads sample stellar data, runs the UPMASK algorithm, and outputs a classification report with scatter plots saved to `results.png`.

## Usage

### Basic usage

```python
from myupmask.data.loader import load_test_data
from myupmask.upmask.dimred import pca_dimred
from myupmask.upmask.clustering import kmeans
from myupmask.upmask.spatialtest import sp_test_runner
from myupmask.upmask.kernel import default_kernel
from myupmask.upmask.outer import outer_loop
from myupmask.reports.basic import print_classification_report

# Load data
spatial_pos, data, label, df = load_test_data()

# Configure kernel parameters
kernel_params = {
    "dimred_func": pca_dimred,
    "clustering_algorithm": kmeans,
    "spatial_test_runner": sp_test_runner
}

# Run UPMASK
results = outer_loop(data, spatial_pos, default_kernel, kernel_params)

# Print report and generate plots
print_classification_report(results, df)
```

### Using HDBSCAN clustering

```python
from myupmask.upmask.clustering import hdbscan

kernel_params = {
    "dimred_func": pca_dimred,
    "clustering_algorithm": hdbscan,
    "spatial_test_runner": sp_test_runner
}

results = outer_loop(data, spatial_pos, default_kernel, kernel_params)
```

### Custom data

Provide your own data as NumPy arrays:

- `spatial_pos` — `(N, 2)` array of sky coordinates (x, y), normalized to [0, 1]
- `data` — `(N, D)` array of feature measurements (e.g., proper motions, photometry)

```python
import numpy as np

spatial_pos = np.array([[0.1, 0.2], [0.8, 0.9], ...])  # (N, 2)
data = np.array([[1.2, -0.5], [-2.0, -2.1], ...])       # (N, D)

results = outer_loop(data, spatial_pos, default_kernel, kernel_params)
```

### Data format

If loading from a CSV file, the expected columns are:

| Column   | Description                       |
|----------|-----------------------------------|
| `x`      | Sky coordinate (horizontal)       |
| `y`      | Sky coordinate (vertical)         |
| `pm_x`   | Proper motion or feature X        |
| `pm_y`   | Proper motion or feature Y        |
| `label`  | Ground truth label (0 or 1)       |

Additional feature columns can be added as needed.

## How It Works

```
┌─────────────────────────────────────────────────┐
│              OUTER LOOP (25 iterations)         │
│                                                 │
│  ┌───────────────────────────────────────────┐  │
│  │            KERNEL LOOP                    │  │
│  │                                           │  │
│  │  1. Dimensionality Reduction (PCA)        │  │
│  │         ↓                                 │  │
│  │  2. Clustering (KMeans / HDBSCAN)         │  │
│  │         ↓                                 │  │
│  │  3. Spatial Test (Ripley's K)             │  │
│  │         ↓                                 │  │
│  │  4. Keep surviving points, repeat         │  │
│  └───────────────────────────────────────────┘  │
│                                                 │
│  Collect surviving indices across iterations    │
│  Compute selection probability for each point   │
└─────────────────────────────────────────────────┘
```

1. **Outer loop** — runs up to 25 iterations, collecting surviving indices each round
2. **Kernel loop** — each outer iteration runs an inner loop that:
   - Reduces dimensionality with PCA (default: 2 components)
   - Clusters data points with KMeans or HDBSCAN
   - Tests each cluster with Ripley's K function for spatial significance
   - Keeps only points from spatially significant clusters
3. **Output** — probability that each point was selected across all outer iterations (threshold > 0.7 used for binary classification)

## API Reference

### `myupmask.upmask.outer`

| Function       | Description                              |
|----------------|------------------------------------------|
| `outer_loop()` | Main entry point. Runs the full UPMASK pipeline. |

### `myupmask.upmask.kernel`

| Function           | Description                          |
|--------------------|--------------------------------------|
| `default_kernel()` | Inner loop: dimred → cluster → test. |

### `myupmask.upmask.dimred`

| Function         | Description                    |
|------------------|--------------------------------|
| `pca_dimred()`   | PCA-based dimensionality reduction. |

### `myupmask.upmask.clustering`

| Function     | Description                      |
|--------------|----------------------------------|
| `kmeans()`   | KMeans clustering.               |
| `hdbscan()`  | HDBSCAN clustering.              |

### `myupmask.upmask.spatialtest`

| Function             | Description                            |
|----------------------|----------------------------------------|
| `ripely_k_func()`    | Ripley's K spatial randomness test.    |
| `sp_test_runner()`   | Runs spatial test on each cluster.     |

### `myupmask.data.loader`

| Function           | Description                    |
|--------------------|--------------------------------|
| `load_test_data()` | Loads built-in test dataset.   |

### `myupmask.reports.basic`

| Function                     | Description                              |
|------------------------------|------------------------------------------|
| `print_classification_report()` | Prints metrics and saves plots.      |

## Docker Usage

```bash
# Build the image
docker build -t myupmask .

# Run the pipeline
docker run myupmask

# Interactive shell
docker run -it myupmask bash
```

## License

This project is licensed under the [MIT License](LICENSE).
