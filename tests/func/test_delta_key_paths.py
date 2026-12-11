"""User-scenario tests for delta key path overlap across unions and nested models."""

import pytest

import datachain as dc
from datachain import C, DataModel
from datachain.lib.file import File
from datachain.lib.utils import DataChainParamsError


class DeltaKey(DataModel):
    a: int
    b: str


@pytest.mark.parametrize("key", ["v.DeltaKey.b", "v.b"])
@pytest.mark.parametrize("target", ["v__DeltaKey__b", "v__b"])
def test_delta_rejects_mutate_of_union_key(test_session, key, target):
    """Mutating a delta key inside a union fails for both short and qualified paths."""
    dc.read_values(
        v=[DeltaKey(a=1, b="x"), 2], output={"v": DeltaKey | int}, session=test_session
    ).save("union_key_source")
    chain = dc.read_dataset(
        "union_key_source", delta=True, delta_on=key, session=test_session
    )
    with pytest.raises(DataChainParamsError, match=f"delta key '{target}'"):
        chain.mutate(**{target: "z"}).save("union_key_result")


def test_delta_copies_union_key_via_parent(test_session):
    """Copying a union parent column satisfies ``delta_result_on`` for nested keys."""
    dc.read_values(
        v=[DeltaKey(a=1, b="x"), 2], output={"v": DeltaKey | int}, session=test_session
    ).save("union_key_copy_source")
    copied = dc.read_dataset(
        "union_key_copy_source",
        delta=True,
        delta_on="v.b",
        delta_result_on="res.b",
        session=test_session,
    ).mutate(res=C("v"))
    assert copied.order_by("res.b").to_values("res") == [DeltaKey(a=1, b="x"), 2]


def test_delta_trailing_underscore_key_isolation(test_session):
    """Delta key ``file_.b`` allows overwriting ``file`` while protecting ``file_``."""
    dc.read_values(
        id=[1, 2],
        file=[DeltaKey(a=1, b="f1"), DeltaKey(a=2, b="f2")],
        file_=[DeltaKey(a=10, b="k1"), DeltaKey(a=20, b="k2")],
        session=test_session,
    ).save("trailing_delta_key_src")
    chain = dc.read_dataset(
        "trailing_delta_key_src", delta=True, delta_on="file_.b", session=test_session
    )
    assert chain.mutate(file="ok").order_by("id").to_values("file") == ["ok", "ok"]
    with pytest.raises(DataChainParamsError, match="delta key 'file_'"):
        chain.mutate(file_="bad")
    with pytest.raises(DataChainParamsError, match="delta key 'file___b'"):
        chain.mutate(file___b="bad")


def test_delta_trailing_underscore_prefix_copy_allows_base_write(test_session):
    """Copying ``a_`` to ``out`` satisfies ``a_.b`` delta while freeing ``a``."""
    dc.read_values(
        a=[DeltaKey(a=1, b="x")], a_=[DeltaKey(a=2, b="y")], session=test_session
    ).save("edge_trail_src")
    t_chain = dc.read_dataset(
        "edge_trail_src",
        delta=True,
        delta_on="a_.b",
        delta_result_on="out.b",
        session=test_session,
    )
    res = t_chain.mutate(out=C("a_"), a=123)
    assert res.to_list("a", "out.b") == [(123, "y")]


def test_delta_gen_rejects_mismatched_key_shape(test_session):
    """Emitting a scalar ``file`` or ``out_key`` when delta expects a model raises."""
    dc.read_values(file=[File(path="a")], session=test_session).save("edge_file_src")
    f_chain = dc.read_dataset(
        "edge_file_src", delta=True, delta_on="file", session=test_session
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        f_chain.gen(lambda file: [("evil",)], output={"file": str}).save(
            "edge_bad_shape"
        )

    dc.read_values(key=[DeltaKey(a=1, b="x")], session=test_session).save(
        "edge_key_src"
    )
    k_chain = dc.read_dataset(
        "edge_key_src",
        delta=True,
        delta_on="key",
        delta_result_on="out_key",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="same shape on both sides"):
        k_chain.gen(
            lambda key: [(key, "evil")], output={"key": DeltaKey, "out_key": str}
        ).save("edge_bad_dst_shape")


@pytest.mark.parametrize(
    "change",
    [
        lambda chain: chain.mutate(file=C("other")),
        lambda chain: chain.mutate(file__path="evil"),
    ],
    ids=["parent_signal", "nested_field"],
)
def test_delta_parent_model_overwrite_protects_nested_key(test_session, change):
    """Overwriting ``file`` or ``file__path`` protects nested ``delta_on`` key."""
    dc.read_values(
        file=[File(path="orig")], other=[File(path="evil")], session=test_session
    ).save("parent_key_src")
    tchain = dc.read_dataset(
        "parent_key_src",
        delta=True,
        delta_on="file.path",
        delta_result_on="dst",
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match="change delta key"):
        change(tchain)
