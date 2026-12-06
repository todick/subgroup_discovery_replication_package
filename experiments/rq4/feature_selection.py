"""RQ4: compare regression feature-selection methods on one train/val/test split.

Each call runs one method on one system with one seed, like the RQ1-RQ3 scripts:

    python experiments/rq4/feature_selection.py distance_based LLVM --seed 0 --method sd_guided
"""

import json
import os
import sys
import time
from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, "./")

from src.cart import fit_cart_model, predict_cart
from src.loaders.datasets import load
from src.sd_guided_fs import apply_selected_rules, build_sd_features
from src.stepwise_fs import predict_stepwise, stepwise_learning

# Plain name: start from all original features. "_empty" suffix: start from an empty model.
METHODS = ["linear", "sd_guided", "sd_guided_empty", "stepwise", "stepwise_empty", "cart"]

# Every metric is computed on every split and saved as "<split>_<name>" (e.g. test_r2).
# To add another metric, import its function and register it here.
METRICS = {
    "r2": r2_score,
    "rmse": root_mean_squared_error,
    "mae": mean_absolute_error,
}

# Work-in-progress settings; move to src/config.py once they are final.
SD_CONFIG = SimpleNamespace(alpha=0.5, ncutpoints=20, sd_depth=5, beam_width=40)
SD_EPSILON = 0.01
SD_N_SUBGROUPS = 5
SD_TOP_K_PER_DIRECTION = 1
STEPWISE_MARGIN = 0.01
STEPWISE_THRESHOLD = 0.01
STEPWISE_BACKWARD_PRUNING = False
CART_MAX_DEPTH = 5  # fixed, not tuned


# Each run_* function fits one method and returns:
#   predictions: {"train": ..., "validation": ..., "test": ...}
#   info:        extra columns for the result row (selected features, coefficients, settings)
#   history:     a DataFrame of iterations, or None


def coefficients_json(intercept, names, values):
    """Store the fitted model as {"intercept": ..., feature: coefficient, ...} in one CSV cell."""
    coefficients = {"intercept": float(intercept)}
    coefficients.update({name: float(value) for name, value in zip(names, values)})
    return json.dumps(coefficients)


def sklearn_coefficients(model, features):
    if isinstance(model, DummyRegressor):
        return coefficients_json(np.ravel(model.constant_)[0], [], [])
    return coefficients_json(model.intercept_, features, model.coef_)


def run_linear(splits, target, features, args):
    model = LinearRegression().fit(splits["train"][features], splits["train"][target])
    predictions = {name: model.predict(df[features]) for name, df in splits.items()}
    info = {
        "n_model_features": len(features),
        "selected_features": "[]",
        "coefficients": sklearn_coefficients(model, features),
    }
    return predictions, info, None


def run_sd_guided(splits, target, features, args, start_empty):
    result = build_sd_features(
        splits["train"],
        splits["validation"],
        target,
        sd_config=SD_CONFIG,
        iterations=args.iterations,
        epsilon=SD_EPSILON,
        n_subgroups=SD_N_SUBGROUPS,
        top_k_per_direction=SD_TOP_K_PER_DIRECTION,
        start_empty=start_empty,
    )
    cols = result.feature_cols
    model = LinearRegression() if cols else DummyRegressor(strategy="mean")
    model.fit(result.train_aug[cols], result.train_aug[target])
    augmented = {
        "train": result.train_aug,
        "validation": result.val_aug,
        "test": apply_selected_rules(splits["test"], result.selected_rules),
    }
    predictions = {name: model.predict(df[cols]) for name, df in augmented.items()}
    info = {
        "n_model_features": len(cols),
        "selected_features": json.dumps(result.selected_rules),
        "coefficients": sklearn_coefficients(model, cols),
        "start_empty": start_empty,
        "max_iterations": args.iterations,
        **vars(SD_CONFIG),
        "epsilon": SD_EPSILON,
        "n_subgroups": SD_N_SUBGROUPS,
        "top_k_per_direction": SD_TOP_K_PER_DIRECTION,
    }
    return predictions, info, result.history


def run_stepwise(splits, target, features, args, start_empty):
    model, selected = stepwise_learning(
        splits["train"],
        splits["validation"],
        target=target,
        max_interaction_order=args.max_interaction_order,
        margin=STEPWISE_MARGIN,
        threshold=STEPWISE_THRESHOLD,
        random_seed=args.seed,
        start_empty=start_empty,
        backward_pruning=STEPWISE_BACKWARD_PRUNING,
    )
    predictions = {
        name: predict_stepwise(df, model, selected) for name, df in splits.items()
    }
    info = {
        "n_model_features": len(selected),
        "selected_features": json.dumps(selected),
        # statsmodels names the intercept "const"
        "coefficients": coefficients_json(
            model.params["const"], selected, model.params[selected]
        ),
        "start_empty": start_empty,
        "max_interaction_order": args.max_interaction_order,
        "margin": STEPWISE_MARGIN,
        "threshold": STEPWISE_THRESHOLD,
        "backward_pruning": STEPWISE_BACKWARD_PRUNING,
    }
    return predictions, info, None


def run_cart(splits, target, features, args):
    model, details = fit_cart_model(
        splits["train"], target, max_depth=CART_MAX_DEPTH, random_state=args.seed
    )
    predictions = {
        name: predict_cart(df, model, details["feature_cols"]) for name, df in splits.items()
    }
    info = {
        # A tree has no coefficients; model size is the features it splits on and its leaves.
        "n_model_features": len(details["selected_features"]),
        "selected_features": json.dumps(details["selected_features"]),
        "max_depth": details["max_depth"],
        "tree_depth": details["tree_depth"],
        "num_leaves": details["num_leaves"],
        "num_nodes": details["num_nodes"],
        "min_samples_split": details["min_samples_split"],
        "min_samples_leaf": details["min_samples_leaf"],
    }
    return predictions, info, None


def compute_metrics(splits, predictions, target):
    """Score every split with every metric in METRICS."""
    scores = {}
    for split, df in splits.items():
        for name, metric in METRICS.items():
            scores[f"{split}_{name}"] = metric(df[target], predictions[split])
    return scores


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('dataset', type=str)
    parser.add_argument('casestudy', type=str)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--method', type=str, default="sd_guided", choices=METHODS)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--max_interaction_order', type=int, default=5)
    parser.add_argument('--target', type=str, default=None,
                        help="Override the measurement target; VP9 defaults to ElapsedTime")
    args = parser.parse_args()

    # Load the data (one-hot, so subgroup rules become simple 0/1 conditions)
    target_override = args.target
    if target_override is None and (args.dataset, args.casestudy) == ("distance_based", "VP9"):
        target_override = "ElapsedTime"
    loader_kwargs = {"target": target_override} if target_override is not None else None
    data = load(args.dataset, args.casestudy, kwargs=loader_kwargs, one_hot=True)
    target = data["target_name"]
    features = data["feature_names"]
    frame = pd.DataFrame(data["data"], columns=features)
    frame[target] = data["target"]

    # Split 60/20/20 into train/validation/test; the seed decides the shuffle
    train_val, test = train_test_split(frame, test_size=0.2, random_state=args.seed)
    train, val = train_test_split(train_val, test_size=0.25, random_state=args.seed)
    splits = {"train": train, "validation": val, "test": test}

    print(f"Running {args.method} on {args.dataset}/{args.casestudy} (target={target}) with seed {args.seed}")

    started = time.perf_counter()
    if args.method == "linear":
        predictions, info, history = run_linear(splits, target, features, args)
    elif args.method == "sd_guided":
        predictions, info, history = run_sd_guided(splits, target, features, args, start_empty=False)
    elif args.method == "sd_guided_empty":
        predictions, info, history = run_sd_guided(splits, target, features, args, start_empty=True)
    elif args.method == "stepwise":
        predictions, info, history = run_stepwise(splits, target, features, args, start_empty=False)
    elif args.method == "stepwise_empty":
        predictions, info, history = run_stepwise(splits, target, features, args, start_empty=True)
    elif args.method == "cart":
        predictions, info, history = run_cart(splits, target, features, args)
    runtime = time.perf_counter() - started

    row = {
        "dataset": args.dataset,
        "casestudy": args.casestudy,
        "method": args.method,
        "target": target,
        "seed": args.seed,
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "n_original_features": len(features),
        **compute_metrics(splits, predictions, target),
        **info,
        "runtime_seconds": runtime,
    }

    path = f"results/RQ4/{args.method}/{args.dataset}/{args.casestudy}"
    os.makedirs(path, exist_ok=True)
    pd.DataFrame([row]).to_csv(f"{path}/{args.seed}.csv", index=False)
    print(", ".join(f"test_{name} = {row[f'test_{name}']:.4f}" for name in METRICS)
          + f" with {row['n_model_features']} features")
    print(f"Results saved to {path}/{args.seed}.csv")

    # Histories go to a separate tree so concat_csvs.py does not mix them with results
    if history is not None:
        history_path = f"results/RQ4_history/{args.method}/{args.dataset}/{args.casestudy}"
        os.makedirs(history_path, exist_ok=True)
        history.to_csv(f"{history_path}/{args.seed}.csv", index=False)
