import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.loaders import datasets, distance_based, workload
from src.loaders.generic import encode_features


def test_encode_features_preserves_binary_columns_and_encodes_other_values():
    features = pd.DataFrame(
        {
            "enabled": [0, 1, 0],
            "constant": [1, 1, 1],
            "size": [2, 4, 2],
            "quality": [0.1, 0.9, 0.1],
            "category": ["a", "b", "a"],
        },
        index=[2, 5, 8],
    )
    original = features.copy(deep=True)

    encoded = encode_features(features, one_hot=True)

    pd.testing.assert_frame_equal(features, original)
    pd.testing.assert_index_equal(encoded.index, features.index)
    for name in ["enabled", "constant"]:
        pd.testing.assert_series_equal(encoded[name], features[name])
    for name in ["size", "quality", "category"]:
        assert name not in encoded.columns
        columns = [f"{name}_{value}" for value in features[name].unique()]
        np.testing.assert_array_equal(encoded[columns].sum(axis=1), 1)
        for value, column in zip(features[name].unique(), columns):
            np.testing.assert_array_equal(encoded[column], features[name] == value)
    assert np.isin(encoded.to_numpy(), [0, 1]).all()


def test_encode_features_defaults_to_numeric():
    features = pd.DataFrame({"size": [2, 4, 8]})
    pd.testing.assert_frame_equal(encode_features(features), features)
    pd.testing.assert_frame_equal(encode_features(features, one_hot=False), features)


CASESTUDIES = [
    (dataset, casestudy)
    for dataset in datasets.datasets
    for casestudy in datasets.get_casestudy_names(dataset)
]


@pytest.mark.parametrize("dataset,casestudy", CASESTUDIES)
def test_one_hot_load_preserves_targets_and_feature_metadata(dataset, casestudy):
    numeric = datasets.load(dataset, casestudy)
    encoded = datasets.load(dataset, casestudy, one_hot=True)

    np.testing.assert_array_equal(encoded["target"], numeric["target"])
    assert encoded["target_name"] == numeric["target_name"]
    assert encoded["data"].shape[0] == numeric["data"].shape[0]
    assert encoded["data"].shape[1] == len(encoded["feature_names"])
    assert len(set(encoded["feature_names"])) == len(encoded["feature_names"])
    assert np.issubdtype(encoded["data"].dtype, np.number)
    assert np.isin(encoded["data"], [0, 1]).all()
    assert not any(name.startswith(encoded["target_name"]) for name in encoded["feature_names"])

    for i, name in enumerate(numeric["feature_names"]):
        values = numeric["data"][:, i]
        if np.isin(values, [0, 1]).all() and name != "workload":
            column = encoded["feature_names"].index(name)
            np.testing.assert_array_equal(encoded["data"][:, column], values)

    if "df" in encoded:
        np.testing.assert_array_equal(
            encoded["df"][encoded["feature_names"]].to_numpy(), encoded["data"]
        )
        np.testing.assert_array_equal(
            encoded["df"][encoded["target_name"]].to_numpy(), encoded["target"]
        )


def test_distance_based_one_hot_encodes_configuration_values_and_excludes_targets():
    options = {"target": "Size"}
    encoded = datasets.load("distance_based", "7z", kwargs=options, one_hot=True)
    numeric = distance_based.load_7z(target="Size")

    assert options == {"target": "Size"}
    np.testing.assert_array_equal(encoded["target"], numeric["target"])
    for name in ["BlockSize", "x", "Files"]:
        values = numeric["data"][:, numeric["feature_names"].index(name)]
        columns = [encoded["feature_names"].index(f"{name}_{v}") for v in np.unique(values)]
        np.testing.assert_array_equal(encoded["data"][:, columns].sum(axis=1), 1)
        for value, column in zip(np.unique(values), columns):
            np.testing.assert_array_equal(encoded["data"][:, column], values == value)
    assert "Performance" not in encoded["feature_names"]
    assert "Size" not in encoded["feature_names"]


@pytest.mark.parametrize("selection", [None, 0, "karte"])
def test_workload_one_hot_preserves_selection_names_and_row_alignment(selection):
    encoded = datasets.load(
        "workload", "batik", kwargs={"workload": selection}, one_hot=True
    )
    numeric = workload.load("batik", "time", workload=selection)

    assert encoded["workloads"] == numeric["workloads"]
    np.testing.assert_array_equal(encoded["target"], numeric["target"])
    pd.testing.assert_index_equal(encoded["df"].index, numeric["df"].index)
    columns = [f"workload_{name}" for name in encoded["workloads"]]
    np.testing.assert_array_equal(encoded["df"][columns].sum(axis=1), 1)
    for i, name in enumerate(columns):
        np.testing.assert_array_equal(encoded["df"][name], numeric["df"]["workload"] == i)


def test_one_hot_flag_can_be_passed_in_loader_kwargs():
    options = {"one_hot": True}
    actual = datasets.load("distance_based", "x264", kwargs=options)
    expected = distance_based.load_x264(one_hot=True)

    assert options == {"one_hot": True}
    assert actual["feature_names"] == expected["feature_names"]
    np.testing.assert_array_equal(actual["data"], expected["data"])
