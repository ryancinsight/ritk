"""Exercise both record families through the installed transform JSON bindings."""
import json

import pytest
import ritk.io as rio


def test_mixed_optimizer_records_keep_order_and_reject_changed_dimension(tmp_path):
    path = tmp_path / "composite.json"
    records = [
        {"type": "translation", "offset": [-1.5, 7.25]},
        {"type": "similarity2d", "parameters": [2., 0.5, -5., 3.],
         "fixed_parameters": [1., 8.]},
        {"type": "thin_plate_spline", "parameters": [0., 0., 1., 0., 0., 1.],
         "fixed_parameters": [0., 0., 2., 0., 0., 3.]},
    ]
    rio.write_transform(str(path), 2, records, "test plane")
    saved = json.loads(path.read_bytes())
    assert list(map(list, saved["transforms"])) == [
        ["Translation"], ["Similarity2D"], ["ThinPlateSpline"]
    ]
    assert saved["transforms"][2]["ThinPlateSpline"]["dimension"] == 2
    assert rio.read_transform(str(path)) == {
        "dimensionality": 2, "description": "test plane", "transforms": records,
    }
    original = path.read_bytes()
    with pytest.raises(OSError, match="inconsistent transform dimensions"):
        rio.write_transform(str(path), 3, records[1:2])
    assert path.read_bytes() == original
    saved["transforms"][2]["ThinPlateSpline"]["dimension"] = 3
    path.write_text(json.dumps(saved))
    with pytest.raises(OSError, match="inconsistent transform dimensions"):
        rio.read_transform(str(path))
