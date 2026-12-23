# Description

PyTorch implementation of the HARNet model for realized volatility forecasting.

# Publication

R. Reisenhofer, X. Bayer, and N. Hautsch <br />
HARNet: A Convolutional Neural Network for Realized Volatility Forecasting <br />
arXiv preprint arXiv:2205.07719, 2022 <br />
[https://doi.org/10.48550/arXiv.2205.07719](https://doi.org/10.48550/arXiv.2205.07719)

Please cite the paper above when using the HARNet package in your research.

# Installation

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management (requires Python 3.11+).

Clone the repository and sync dependencies:

```bash
cd HARNet
uv sync
```

This creates a `.venv` virtual environment, installs all locked dependencies from `uv.lock`, and installs the `harnet` package in editable mode.

If you prefer not to use `uv`, you can still install the package with pip:

```bash
pip install -e .
```

# Usage

From the `HARNet` root directory, run single experiments based on one of the preset configuration files:

```bash
uv run harnet ./configs/RV/RecField_20/HAR20_OLS.in
uv run harnet ./configs/RV/RecField_20/QLIKE/HARNet20_QLIKE_OLS.in
```

Start experiments for all preset configuration files:

```bash
uv run /bin/bash run_all.sh
```

You can also activate `.venv` (`source .venv/bin/activate`) and run `harnet` directly.

Results and TensorBoard logs for all experiments are saved in `./results` and `./tb` (or the paths configured in your `.in` file).

# About

The HARNet package was developed by Rafael Reisenhofer and Xandro Bayer.

The data in [data/MAN_data.csv](data/MAN_data.csv) was obtained from the [Oxford-Man Institute website](https://realized.oxford-man.ox.ac.uk).

If you have any questions, please contact [rafael.reisenhofer@uni-bremen.de](mailto:rafael.reisenhofer@uni-bremen.de).
