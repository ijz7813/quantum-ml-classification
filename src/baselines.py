"""Shared Iris split and fixed classical baselines for the quantum comparison."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

SEED = 42
CLASS_NAMES = ['versicolor', 'virginica']
FEATURE_NAMES = ['petal length (cm)', 'petal width (cm)']


def prepare_data():
    """Split before scaling; preserve original Iris row IDs for reproducibility."""
    iris = load_iris()
    ids = np.flatnonzero(iris.target != 0)
    train_ids, test_ids = train_test_split(
        ids, test_size=0.2, random_state=SEED, stratify=iris.target[ids]
    )
    x_train_raw = iris.data[train_ids, 2:4]
    x_test_raw = iris.data[test_ids, 2:4]
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    return {
        'x_train': scaler.fit_transform(x_train_raw),
        'x_test': scaler.transform(x_test_raw),
        'x_train_raw': x_train_raw, 'x_test_raw': x_test_raw,
        'y_train': iris.target[train_ids] - 1,
        'y_test': iris.target[test_ids] - 1,
        'train_ids': train_ids, 'test_ids': test_ids, 'scaler': scaler,
    }


def run_baselines(data):
    """Fixed settings, no test-based tuning. Timings include fit/predict only."""
    models = {
        'Logistic regression': LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        'RBF SVM': SVC(C=1.0, kernel='rbf', gamma='scale'),
    }
    rows, predictions = [], {}
    for name, model in models.items():
        start = perf_counter()
        model.fit(data['x_train'], data['y_train'])
        fit_seconds = perf_counter() - start
        start = perf_counter()
        prediction = model.predict(data['x_test'])
        predict_seconds = perf_counter() - start
        predictions[name] = prediction
        rows.append({
            'model': name, 'test_accuracy': accuracy_score(data['y_test'], prediction),
            'train_accuracy': model.score(data['x_train'], data['y_train']),
            'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
            'n_train': len(data['y_train']), 'n_test': len(data['y_test']), 'split_seed': SEED,
        })
    return pd.DataFrame(rows), models, predictions


def save_results(data, metrics, predictions, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / 'classical_metrics.csv', index=False)
    pd.DataFrame({'iris_row_id': data['test_ids'], 'true_label': data['y_test'],
                  **predictions}).to_csv(output_dir / 'classical_predictions.csv', index=False)
    metadata = {
        'split_seed': SEED, 'features': FEATURE_NAMES, 'classes': CLASS_NAMES,
        'train_ids': data['train_ids'].tolist(), 'test_ids': data['test_ids'].tolist(),
        'scaler_training_min': data['scaler'].data_min_.tolist(),
        'scaler_training_max': data['scaler'].data_max_.tolist(),
        'confusion_matrices': {name: confusion_matrix(data['y_test'], pred, labels=[0, 1]).tolist()
                               for name, pred in predictions.items()},
        'note': 'Single fixed split; preliminary results, no hyperparameter tuning. Timings vary by machine.',
    }
    (output_dir / 'experiment.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    data = prepare_data()
    metrics, models, predictions = run_baselines(data)
    save_results(data, metrics, predictions, Path(__file__).resolve().parents[1] / 'results')
    print(metrics.to_string(index=False))
