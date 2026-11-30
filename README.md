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

Use Python 3.11 or 3.12 in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

On Windows, activate with `.venv\Scripts\activate` instead.

The requirements specify starting compatibility ranges, not a tested lockfile. After validating an environment, record exact versions with `python -m pip freeze > requirements-lock.txt`.

## Project organization

- `notebooks/`: exploration, training, and presentation notebooks.
- `src/`: reusable preprocessing and model code.
- `results/`: small metrics files and final figures; include seeds and settings.
- `reports/`: report and presentation materials.

## Milestones

- [ ] Load and visualize the two-class Iris dataset.
- [ ] Implement shared preprocessing and classical baselines.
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

Repository scaffold only. Models and experiments have not yet been implemented or run.
