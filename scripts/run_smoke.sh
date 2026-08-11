#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_ROOT"

.venv/bin/python -m pytest
.venv/bin/python scripts/smoke_synthetic.py --device mps
.venv/bin/python scripts/smoke_mnist_train_val.py --device mps

