import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor


def fit_cart_model(
    train_df: pd.DataFrame,
    target: str = "Performance",
    max_depth: int = 5,
    random_state: int = 42,
) -> tuple[DecisionTreeRegressor, dict]:
    """Fit CART on the training split, with a maximum depth of five by default."""

    feature_cols = [c for c in train_df.columns if c != target]

    model = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=random_state,
    )

    model.fit(train_df[feature_cols], train_df[target])
    split_feature_indices = set(model.tree_.feature)
    selected_features = [
        name for i, name in enumerate(feature_cols) if i in split_feature_indices
    ]

    details = {
        "feature_cols": feature_cols,
        "selected_features": selected_features,
        "max_depth": model.max_depth,
        "tree_depth": model.get_depth(),
        "min_samples_split": model.min_samples_split,
        "min_samples_leaf": model.min_samples_leaf,
        "num_nodes": model.tree_.node_count,
        "num_leaves": model.get_n_leaves(),
    }

    return model, details


def predict_cart(
    df: pd.DataFrame,
    model: DecisionTreeRegressor,
    feature_cols: list[str],
) -> np.ndarray:
    """Predict using the feature order from training."""

    return model.predict(df[feature_cols])
