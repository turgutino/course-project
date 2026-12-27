import json
import os
import tempfile

import numpy as np
import pytest

from routerkit.adapter_generic import export_pair_jsonl, load_generic_pair
from routerkit.data import PairData


def _pair(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return PairData([("d", "s", i) for i in range(n)], np.array(["a"] * 10 + ["b"] * (n - 10)), rng.random(n), rng.random(n),
                    rng.random(n), rng.random(n) + 1, rng.random(n) * 100, rng.random(n) * 50, rng.normal(size=(n, 3)))


def test_roundtrip():
    d = _pair()
    p = os.path.join(tempfile.mkdtemp(), "x.jsonl")
    export_pair_jsonl(d, p, "cheap", "exp", ["f1", "f2", "f3"])
    e, head = load_generic_pair(p)
    assert head["cheap"] == "cheap" and len(e) == len(d)
    for f in ("tasks", "s_cheap", "s_exp", "c_cheap", "c_exp", "prompt_tokens", "cheap_tokens", "feats"):
        assert np.array_equal(getattr(d, f), getattr(e, f))


def test_export_refuses_overwrite():
    d = _pair()
    p = os.path.join(tempfile.mkdtemp(), "x.jsonl")
    export_pair_jsonl(d, p, "c", "e", ["a", "b", "c"])
    with pytest.raises(FileExistsError):
        export_pair_jsonl(d, p, "c", "e", ["a", "b", "c"])


def test_missing_field_is_reported():
    p = os.path.join(tempfile.mkdtemp(), "bad.jsonl")
    with open(p, "w", encoding="utf8") as f:
        f.write(json.dumps({"format": "routerkit-pair-v1", "cheap": "c", "expensive": "e", "feature_names": ["a"]}) + "\n")
        f.write(json.dumps({"id": "1", "task": "t", "cheap": {"score": 1, "cost": 1, "ptok": 1, "ctok": 1, "features": [0.1]}}) + "\n")
    with pytest.raises(ValueError):
        load_generic_pair(p)


def test_wrong_format_rejected():
    p = os.path.join(tempfile.mkdtemp(), "w.jsonl")
    open(p, "w", encoding="utf8").write(json.dumps({"format": "other"}) + "\n")
    with pytest.raises(ValueError):
        load_generic_pair(p)
