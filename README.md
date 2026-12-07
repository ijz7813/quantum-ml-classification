# Quantum ML Classification

Quantum computing final project exploring how a Qiskit variational quantum classifier (VQC) compares with classical machine learning.

## Research question

How does a VQC compare with classical classifiers on a small classification task, and how does circuit depth affect accuracy and training cost?

## Planned experiment

- **Data:** Iris, initially versicolor vs. virginica, using petal length and width.
- **Classical models:** logistic regression and an RBF support vector classifier.
- **Quantum model:** two-qubit VQC with feature encoding, parameterized gates, measurement, and a classical optimizer.
- **Controlled variable:** 1, 2, and 3 trainable circuit layers.
- **Repetitions:** five initialization seeds per quantum configuration.
- **Metrics:** test accuracy, confusion matrix, training/prediction time, loss curves, and circuit resources.

Use the same stratified train/test split and features for all models. Fit scaling on training data only. Choose settings using training/validation data; reserve the test set for final evaluation. Label simulator runtime explicitly: it is not evidence of quantum hardware speedup.

## Setup

This environment was validated with Python 3.13.4 on macOS (Apple Silicon). Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

On Windows, activate with `.venv\Scripts\activate` instead.

The installed versions are recorded in `requirements-lock.txt`. To reproduce this environment, install with `python -m pip install -r requirements-lock.txt`. Other platforms may require compatible version adjustments.

## Project organization

- `notebooks/`: exploration, training, and presentation notebooks.
- `src/`: reusable preprocessing and model code.
- `results/`: small metrics files and final figures; include seeds and settings.
- `reports/`: report and presentation materials.

## Milestones

- [x] Load and visualize the two-class Iris dataset.
- [x] Implement shared preprocessing and classical baselines.
- [ ] Train a one-layer VQC on a simulator.
- [ ] Run the circuit-layer experiment with repeated seeds.
- [ ] Compare accuracy, runtime, convergence, and variability.
- [ ] Finish the report, circuit diagram, and presentation.

## Collaboration

Create a branch for each task, make small commits, and open a pull request before merging into `main`. Clear notebook outputs before committing if they contain large results or private information. Never commit credentials or IBM Quantum tokens.

## References

- [Qiskit Machine Learning](https://qiskit-community.github.io/qiskit-machine-learning/)
- [Qiskit: training a quantum model on a real dataset](https://qiskit-community.github.io/qiskit-machine-learning/tutorials/02a_training_a_quantum_model_on_a_real_dataset.html)
- [scikit-learn Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)

## Status

The first notebook implements data exploration and fixed classical baselines. Quantum training is the next milestone.

Open `notebooks/01_classical_baselines.ipynb` in Jupyter and run its cells in order. It saves metrics, test predictions, split metadata, and figures under `results/`. You can also run the baselines without Jupyter:

```bash
python src/baselines.py
```

These are preliminary results on one 20-example test set. Each error changes accuracy by five percentage points. Do not tune models against this test set; use validation within the training set for further development.

## Comparing the notebooks

1. Run `notebooks/01_classical_baselines.ipynb` for the classical walkthrough.
2. Run `notebooks/QCFinalProjectv2.ipynb` for all 15 quantum experiments. This also reruns the classical models in the same environment.
3. Run `notebooks/02_comparison.ipynb` to validate row IDs, labels, and exported accuracies and generate the comparison figure.

On qBraid, clone the full repository so `src/` is available. Install dependencies before running notebooks; the notebooks do not upgrade packages during execution. All results are local finite-shot statevector simulation (1024 shots), not hardware runs. Initial parameters and sampler randomness are explicitly seeded. Circuit depth is measured after decomposition into a recorded common gate basis, not against a hardware target.

Use all five runs per layer, not the best test run. Across-seed standard deviation describes initialization/sampling variation on one split; it does not estimate generalization uncertainty. This is an exploratory comparison on an already-inspected test set. Further tuning must use training-only validation and an independent final evaluation. Runtime measurements are descriptive and not quantum speedup evidence.
