"""Reproducible, finite-shot simulator experiment using the shared Iris split."""
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from sklearn.metrics import accuracy_score

from baselines import prepare_data, run_baselines, save_results


def run_experiment(output_dir, seeds=(10, 20, 30, 40, 50), layers=(1, 2, 3), maxiter=100, shots=1024):
    data = prepare_data()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Rerun both baselines in this same process/environment for contextual timing.
    classical, _, classical_predictions = run_baselines(data)
    save_results(data, classical, classical_predictions, output_dir)
    rows, prediction_rows, runs = [], [], []
    for depth in layers:
        for seed in seeds:
            feature_map = zz_feature_map(2, reps=1)
            ansatz = real_amplitudes(2, reps=depth)
            initial_point = np.random.default_rng(seed).uniform(-np.pi, np.pi, ansatz.num_parameters)
            losses = []
            model = VQC(feature_map=feature_map, ansatz=ansatz,
                        optimizer=COBYLA(maxiter=maxiter), initial_point=initial_point,
                        sampler=StatevectorSampler(default_shots=shots, seed=seed),
                        callback=lambda weights, loss: losses.append(float(loss)))
            start = perf_counter()
            model.fit(data['x_train'], data['y_train'])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            pred = np.asarray(model.predict(data['x_test'])).reshape(-1).astype(int)
            predict_seconds = perf_counter() - start
            circuit = feature_map.compose(ansatz)
            compiled = transpile(circuit, basis_gates=['rz', 'sx', 'x', 'cx'], optimization_level=0)
            rows.append(dict(model='VQC', layers=depth, seed=seed,
                             test_accuracy=accuracy_score(data['y_test'], pred),
                             fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                             n_train=80, n_test=20, split_seed=42, shots=shots,
                             circuit_depth=compiled.depth(), parameters=ansatz.num_parameters,
                             loss_evaluations=len(losses)))
            for row_id, truth, guess in zip(data['test_ids'], data['y_test'], pred):
                prediction_rows.append(dict(layers=depth, seed=seed, iris_row_id=int(row_id),
                                            true_label=int(truth), quantum_prediction=int(guess)))
            runs.append(dict(layers=depth, seed=seed, initial_point=initial_point.tolist(),
                             loss_history=losses, fitted_parameters=model.weights.tolist()))
            print(f'Layers={depth}, seed={seed}: accuracy={rows[-1]["test_accuracy"]:.2f}', flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / 'quantum_metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(output_dir / 'quantum_predictions.csv', index=False)
    metadata = dict(backend='Qiskit StatevectorSampler (local, finite shots; no hardware noise)',
                    shots=shots, optimizer='COBYLA', maxiter=maxiter,
                    seeds=list(seeds), layers=list(layers),
                    depth_basis=['rz', 'sx', 'x', 'cx'], depth_optimization_level=0,
                    python=platform.python_version(), platform=platform.platform(),
                    versions={p: version(p) for p in ['qiskit', 'qiskit-machine-learning', 'numpy', 'scikit-learn']},
                    train_ids=data['train_ids'].tolist(), test_ids=data['test_ids'].tolist(), runs=runs)
    (output_dir / 'quantum_experiment.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metrics
