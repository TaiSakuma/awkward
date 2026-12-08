# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


@pytest.mark.parametrize(
    "array",
    [
        ak.Array([1, [2]]),
        ak.Array([[[1]], [2]]),
        ak.Array([[[[1]], [2]]]),
        ak.Array([[[1]], [2], None]),
        ak.to_regular(ak.Array([[[[1]], [2]]]), axis=1),
        ak.Array([[[[1]], [2]]])[[0], 0:1],
        ak.Array([[[1]], [2]])[0:0],
        ak.Array([[[1]], [{"x": 2}]]),
        ak.Array([["one", [2]]]),
    ],
)
def test_union_different_depths(array):
    assert array.ndim == -1
    assert array.layout.purelist_depth == -1
    assert array.layout.form.purelist_depth == -1


def test_listarray():
    layout = ak.to_layout([[[[1]], [2]]])
    as_list = ak.contents.ListArray(layout.starts, layout.stops, layout.content)
    assert as_list.content.purelist_depth == -1
    assert as_list.purelist_depth == -1
    assert as_list.form.purelist_depth == -1


@pytest.mark.parametrize(
    ("array", "ndim"),
    [
        (ak.Array([1, 2]), 1),
        (ak.Array([[1], [2]]), 2),
        (ak.Array([[[1]], [[2]]]), 3),
        (ak.Array([[1], ["two"]]), 2),
        (ak.Array([[[1]], [["two"]]]), 3),
    ],
)
def test_union_same_depths(array, ndim):
    assert array.ndim == ndim
    assert array.layout.purelist_depth == ndim
    assert array.layout.form.purelist_depth == ndim
