# sd_guided_features.py

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from src.methods import run_beam_mean


"""
SD-guided feature selection.
Contains the core logic for:
- fitting the current regression model
- discovering residual-based subgroup rules
- selecting subgroup-derived features
- returning clean selection results
"""


OPS = ["<=", ">=", "==", "!=", "<", ">"]


@dataclass
class SDGuidedResult:
    """Output container for SD-guided feature selection
    Contains:
    train_aug: DataFrame with augmented sd rules
    val_aug : same as train_aug but for val
    selected_rules: list of selected rules
    original_features: as list
    feature_cols
    history: as DataFrame
    final_val_score as float

    """

    train_aug: pd.DataFrame
    val_aug: pd.DataFrame
    selected_rules: list
    original_features: list
    feature_cols: list
    history: pd.DataFrame
    final_val_score: float


def add_new_rule(df: pd.DataFrame, rule: str, name: str) -> pd.DataFrame:
    """Add a binary feature column from a subgroup rule string."""

    rule = rule.strip().strip("'")
    parts = [p.strip() for p in rule.split(" AND ") if p.strip()]

    mask = np.ones(len(df), dtype=bool)

    for part in parts:
        op = next((o for o in OPS if o in part), None)

        if op is None:
            raise ValueError(f"Can't find operator in: {part!r}")

        feat, val = [x.strip() for x in part.split(op, 1)]

        if feat not in df.columns:
            raise KeyError(f"Unknown feature: {feat!r}")

        value = float(val)
        series = df[feat]

        if op == "==":
            cond = series == value
        elif op == "!=":
            cond = series != value
        elif op == "<":
            cond = series < value
        elif op == "<=":
            cond = series <= value
        elif op == ">":
            cond = series > value
        elif op == ">=":
            cond = series >= value

        mask &= cond.to_numpy()

    df[name] = mask.astype("int8")

    return df


def build_sd_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
    sd_config: Any = None,
    iterations: int = 10,
    sd_alpha: float | None = None,
    epsilon: float = 0.01,
    n_subgroups: int = 5,
    top_k_per_direction: int = 1,
    start_empty: bool = False,
) -> SDGuidedResult:
    """
    Learn subgroup discoveryderived features from validation residuals.

    Returns augmented data, selected rules, feature columns, iteration history,
    and the final validation score. Without sd_config, beam search defaults to
    alpha=0.5, ncutpoints=20, sd_depth=5, and beam_width=40. An explicit sd_alpha
    overrides the config's alpha without changing the supplied config.

    With start_empty=True, begin with the training target's mean prediction and
    fit only accepted subgroup features. Original features still define the
    subgroup search space. The default starts with all original features.
    """

    if sd_config is None:
        beam_config = SimpleNamespace(
            alpha=0.5,
            ncutpoints=20,
            sd_depth=5,
            beam_width=40,
        )
    else:
        beam_config = copy(sd_config)
    if sd_alpha is not None:
        beam_config.alpha = sd_alpha

    original_features = [c for c in train_df.columns if c != target]
    feature_cols = [] if start_empty else original_features.copy()

    train_aug = train_df.copy()
    val_aug = val_df.copy()

    selected_rules = []
    rules_seen = set()
    history = []

    model = _fit_model(train_aug, target, feature_cols)

    current_val_score = model.score(
        val_aug[feature_cols],
        val_aug[target],
    )

    for iteration in range(1, iterations + 1):
        model = _fit_model(train_aug, target, feature_cols)

        val_pred = model.predict(val_aug[feature_cols])
        y_val = val_aug[target].to_numpy()
        val_resid = val_pred - y_val

        sd_X = val_aug[original_features].to_numpy()

        _, rules_pos = run_beam_mean(
            sd_X,
            val_resid,
            beam_config,
            n_subgroups,
            original_features,
        )

        _, rules_neg = run_beam_mean(
            sd_X,
            -val_resid,
            beam_config,
            n_subgroups,
            original_features,
        )

        candidate_rules = _collect_candidate_rules(
            rules_pos=rules_pos,
            rules_neg=rules_neg,
            rules_seen=rules_seen,
            top_k_per_direction=top_k_per_direction,
        )

        if not candidate_rules:
            history.append({
                "iteration": iteration,
                "current_val_r2": current_val_score,
                "best_candidate_val_r2": np.nan,
                "improvement": np.nan,
                "best_rule": None,
                "num_candidates": 0,
                "accepted": False,
                "stop_reason": "no_candidates",
                "num_selected_rules": len(selected_rules),
                "num_features": len(feature_cols),
            })
            break

        best_rule, best_val_score = _find_best_candidate_rule(
            train_df=train_aug,
            val_df=val_aug,
            target=target,
            current_features=feature_cols,
            candidate_rules=candidate_rules,
            current_val_score=current_val_score,
        )

        improvement = best_val_score - current_val_score
        accepted = best_rule is not None and improvement >= epsilon

        history.append({
            "iteration": iteration,
            "current_val_r2": current_val_score,
            "best_candidate_val_r2": best_val_score,
            "improvement": improvement,
            "best_rule": best_rule,
            "num_candidates": len(candidate_rules),
            "accepted": accepted,
            "stop_reason": None if accepted else "epsilon_or_no_improvement",
            "num_selected_rules": len(selected_rules) + int(accepted),
            "num_features": len(feature_cols) + int(accepted),
        })

        if not accepted:
            break

        add_new_rule(train_aug, best_rule, best_rule)
        add_new_rule(val_aug, best_rule, best_rule)

        selected_rules.append(best_rule)
        rules_seen.add(best_rule)
        feature_cols.append(best_rule)

        current_val_score = best_val_score

    return SDGuidedResult(
        train_aug=train_aug,
        val_aug=val_aug,
        selected_rules=selected_rules,
        original_features=original_features,
        feature_cols=feature_cols,
        history=pd.DataFrame(history),
        final_val_score=current_val_score,
    )


def _fit_model(df: pd.DataFrame, target: str, feature_cols: list):
    """Fit a regression model, using the training mean when no features exist."""
    model = LinearRegression() if feature_cols else DummyRegressor(strategy="mean")
    return model.fit(df[feature_cols], df[target])


def apply_selected_rules(
    df: pd.DataFrame,
    selected_rules: list,
) -> pd.DataFrame:
    """Apply selected subgroup discovery derived rules to a dataframe."""

    df_aug = df.copy()

    for rule in selected_rules:
        add_new_rule(df_aug, rule, rule)

    return df_aug


def _collect_candidate_rules(
    rules_pos,
    rules_neg,
    rules_seen,
    top_k_per_direction,
):
    """Collect unseen candidate rules from both residual directions."""

    candidate_rules = []

    for rules in [rules_pos, rules_neg]:
        added_from_direction = 0

        if not rules:
            continue

        for rule in rules:
            if rule in rules_seen:
                continue

            candidate_rules.append(rule)
            added_from_direction += 1

            if added_from_direction >= top_k_per_direction:
                break

    return list(dict.fromkeys(candidate_rules))


def _find_best_candidate_rule(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target: str,
    current_features: list,
    candidate_rules: list,
    current_val_score: float,
):
    """Return the candidate rule with the best validation R²."""

    best_rule = None
    best_val_score = current_val_score

    for rule in candidate_rules:
        train_tmp = train_df.copy()
        val_tmp = val_df.copy()

        add_new_rule(train_tmp, rule, rule)
        add_new_rule(val_tmp, rule, rule)

        candidate_features = current_features + [rule]

        candidate_model = LinearRegression()
        candidate_model.fit(
            train_tmp[candidate_features],
            train_tmp[target],
        )

        candidate_val_score = candidate_model.score(
            val_tmp[candidate_features],
            val_tmp[target],
        )

        if candidate_val_score > best_val_score:
            best_val_score = candidate_val_score
            best_rule = rule

    return best_rule, best_val_score
