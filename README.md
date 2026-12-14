# VACathon

Can the structure of a C function help a model classify it as potentially vulnerable? This research prototype represents functions as graphs and trains a relational graph convolutional network for binary classification.

## From code to a prediction

1. [Parsing](src/ast_utils.py) uses Tree-sitter to turn source text into syntax nodes and relationships. A call to a particular function alone does not establish a vulnerability.
2. [Preprocessing](src/data.py) builds a node vocabulary from the training split and exports PyTorch Geometric graphs for training, validation and testing. The default source is [BigVul](https://huggingface.co/datasets/bstee615/bigvul).
3. [The classifier](src/model.py) uses relational graph convolutions and pools node representations into a graph representation.
4. [Training](src/train.py) includes focal loss and hard-example sampling. It fits an isotonic calibrator on validation predictions, chooses a threshold there and applies it to test predictions.

## Run a small experiment

Use Python 3.12 and uv from the repository root. The environment includes PyTorch and can require a substantial download. Check dataset access and terms before downloading. Only load locally generated graph files and trusted checkpoints.

```sh
uv sync
uv run python -m src.data --help
uv run python -m src.train --help
uv run python -m src.data --limit 100 --out_dir data/smoke
mkdir -p checkpoints
uv run python -m src.train --data-dir data/smoke --epochs 1 --batch-size 8 --ckpt-path checkpoints/smoke.pt
```

The limit applies per split. Check that the sample contains both labels before interpreting metrics. A short run checks the pipeline and cannot establish generalization.

## Reading the results

The trainer reports precision, recall, F1, accuracy and calibration error. The default precision target of 0.85 guides threshold selection. It is not a measured result. For a comparison, record the dataset revision, split sizes, class counts, seed, environment and checkpoint alongside the held-out metrics.

Predictions are research signals for manual review. A positive label does not confirm a defect, and a negative label cannot establish that code is safe.
