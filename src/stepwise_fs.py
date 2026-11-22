"""Stepwise regression with validation-based selection of interaction terms."""

import itertools
import random

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score
from statsmodels.regression.linear_model import RegressionResultsWrapper


def create_interaction_terms(
    train_X: pd.DataFrame,
    val_X: pd.DataFrame,
    selected_features: set[str],
    initial_features: set[str],
    forbidden_features: set[str],
    interaction_threshold: int = 5,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, set[str]]:
    """Generate products using the supplied algorithm's interaction hierarchy.

    Pairs combine a selected main effect with any original feature. Higher-order
    products require their main effects and at least order-1 selected products
    of the preceding order. Constant training products are discarded.
    """
    if interaction_threshold <= 1:
        return [], train_X, val_X, forbidden_features

    main_effects = sorted(f for f in selected_features if "$$" not in f)
    train_columns = {}
    val_columns = {}

    def add_interaction(terms):
        terms = sorted(terms)
        name = "$$".join(terms)
        if name in selected_features or name in forbidden_features:
            return
        forbidden_features.add(name)
        product = train_X[terms].prod(axis=1)
        if product.nunique() > 1:
            train_columns[name] = product
            val_columns[name] = val_X[terms].prod(axis=1)

    for feature in main_effects:
        for initial_feature in sorted(initial_features):
            if initial_feature != feature:
                add_interaction([feature, initial_feature])

    for order in range(3, interaction_threshold + 1):
        for terms in itertools.combinations(main_effects, order):
            selected_subsets = sum(
                "$$".join(subset) in selected_features
                for subset in itertools.combinations(terms, order - 1)
            )
            if selected_subsets >= order - 1:
                add_interaction(terms)

    if train_columns:
        # Append candidates together instead of copying both frames per product.
        train_X = pd.concat([train_X, pd.DataFrame(train_columns)], axis=1)
        val_X = pd.concat([val_X, pd.DataFrame(val_columns)], axis=1)
    return list(train_columns), train_X, val_X, forbidden_features


def fit_ols_model(
    X: pd.DataFrame, y: pd.Series, features: list[str]
) -> RegressionResultsWrapper:
    """Fit OLS with an intercept, including the empty-feature baseline."""
    design = sm.add_constant(X[features], has_constant="add")
    return sm.OLS(y, design).fit()


def calculate_r2_loss(y_true, y_pred) -> float:
    return 1 - r2_score(y_true, y_pred)


def fit_and_evaluate(
    train_X: pd.DataFrame,
    train_y: pd.Series,
    val_X: pd.DataFrame,
    val_y: pd.Series,
    features: set[str],
    feature: str | None = None,
) -> tuple[str | None, float]:
    selected = sorted(features | {feature}) if feature is not None else sorted(features)
    model = fit_ols_model(train_X, train_y, selected)
    prediction = model.predict(sm.add_constant(val_X[selected], has_constant="add"))
    return feature, calculate_r2_loss(val_y, prediction)


def forward_selection(
    train_X: pd.DataFrame,
    train_y: pd.Series,
    val_X: pd.DataFrame,
    val_y: pd.Series,
    margin: float = 1e-2,
    threshold: float = 1e-2,
    random_seed: int = 42,
    max_interaction_order: int = 5,
    start_empty: bool = True,
) -> tuple[set[str], pd.DataFrame, pd.DataFrame]:
    """Select main effects/products from an empty or original-feature model.

    Empty-start preserves the original infinite-error initialization, accepting
    the first feature to seed interaction generation. Linear-start fits all
    original features and generates interaction candidates before searching.
    Subsequent additions must improve validation R² by at least margin before
    acceptance. threshold is the desired remaining loss (1-R²).
    """
    rng = random.Random(random_seed)
    initial_features = set(train_X.columns)
    selected = set() if start_empty else initial_features.copy()
    remaining = initial_features - selected
    forbidden = set()
    if start_empty:
        current_error = float("inf")
    else:
        _, current_error = fit_and_evaluate(train_X, train_y, val_X, val_y, selected)
        if current_error > threshold:
            interactions, train_X, val_X, forbidden = create_interaction_terms(
                train_X,
                val_X,
                selected,
                initial_features,
                forbidden,
                max_interaction_order,
            )
            remaining.update(interactions)

    while remaining and current_error > threshold:
        errors = {}
        for feature in sorted(remaining):
            _, errors[feature] = fit_and_evaluate(
                train_X, train_y, val_X, val_y, selected, feature
            )

        best_error = min(errors.values())
        improvement = current_error - best_error
        if improvement <= 0 or improvement < margin:
            break

        candidates = sorted(f for f, error in errors.items() if error == best_error)
        best_feature = rng.choice(candidates)
        selected.add(best_feature)
        remaining.remove(best_feature)
        current_error = best_error

        if current_error <= threshold:
            break

        interactions, train_X, val_X, forbidden = create_interaction_terms(
            train_X,
            val_X,
            selected,
            initial_features,
            forbidden,
            max_interaction_order,
        )
        remaining.update(interactions)

    return selected, train_X, val_X


def backward_selection(
    features: set[str],
    train_X: pd.DataFrame,
    train_y: pd.Series,
    val_X: pd.DataFrame,
    val_y: pd.Series,
) -> list[str]:
    """Remove features when validation R² is maintained or improved."""
    features = sorted(features)
    _, current_error = fit_and_evaluate(
        train_X, train_y, val_X, val_y, set(features)
    )

    while len(features) > 1:
        errors = {}
        for feature in features:
            _, error = fit_and_evaluate(
                train_X, train_y, val_X, val_y, set(features) - {feature}
            )
            if error <= current_error:
                errors[feature] = error
        if not errors:
            break

        best_error = min(errors.values())
        candidates = [f for f, error in errors.items() if error == best_error]
        # Preserve the original preference for removing more complex terms.
        excluded = max(candidates, key=lambda f: (f.count("$$"), f))
        features.remove(excluded)
        current_error = best_error

    return features


def stepwise_learning(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str = "Performance",
    max_interaction_order: int = 5,
    margin: float = 1e-2,
    threshold: float = 1e-2,
    random_seed: int = 42,
    start_empty: bool = True,
    backward_pruning: bool = False,
) -> tuple[RegressionResultsWrapper, list[str]]:
    """Fit on training rows and select main effects/products using validation R².

    Returns the fitted OLS model and the ordered names of its input features.
    Input frames are left unchanged. Use predict_stepwise to evaluate new rows.
    By default, start empty and force the first feature as in the supplied
    implementation. Set start_empty=False to start from all original features.
    By default, both modes keep the forward-selected model. Set
    backward_pruning=True to prune afterwards, which may remove original features.
    """
    train_X = train_df.drop(columns=[target]).copy()
    val_X = val_df.drop(columns=[target]).copy()
    train_y, val_y = train_df[target], val_df[target]

    selected, train_X, val_X = forward_selection(
        train_X,
        train_y,
        val_X,
        val_y,
        margin,
        threshold,
        random_seed,
        max_interaction_order,
        start_empty=start_empty,
    )
    if backward_pruning:
        features = backward_selection(selected, train_X, train_y, val_X, val_y)
    else:
        features = sorted(selected)
    return fit_ols_model(train_X, train_y, features), features


def apply_selected_interactions(
    df: pd.DataFrame, selected_features: list[str]
) -> pd.DataFrame:
    """Recreate selected products from their original inputs on new rows."""
    augmented = df.copy()
    for feature in selected_features:
        if "$$" in feature and feature not in augmented.columns:
            augmented[feature] = augmented[feature.split("$$")].prod(axis=1)
    return augmented


def predict_stepwise(
    df: pd.DataFrame,
    model: RegressionResultsWrapper,
    selected_features: list[str],
) -> np.ndarray:
    """Predict from feature-only rows or frames containing any target column."""
    augmented = apply_selected_interactions(df, selected_features)
    design = sm.add_constant(augmented[selected_features], has_constant="add")
    return np.asarray(model.predict(design))
