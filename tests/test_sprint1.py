import pandas as pd

from intrasec.data import validate_feature_schema
from intrasec.graph import build_local_graph


def test_schema_validation_reports_missing_features():
    report = validate_feature_schema(pd.DataFrame({"A": [1]}), ["A", "B"])
    assert report["compatible"] is False
    assert report["missing"] == ["B"]


def test_local_graph_has_multihop_recommendation_path():
    frame = pd.DataFrame({"Flow Duration": [10], "Label": ["DDoS"], "Feature": [99]})
    graph = build_local_graph(frame, predictions=["DDoS"], limit=1)
    paths = graph.investigate("flow_0", hops=3)
    assert graph.stats()["nodes"] >= 3
    assert any(path["relationships"] == ["PREDICTED_AS", "HAS_RECOMMENDATION"] for path in paths)
