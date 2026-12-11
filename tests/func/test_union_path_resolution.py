"""User-scenario tests for union path resolution, hidden fields, and grouping."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.dc import DatasetMergeError
from datachain.lib.file import File
from datachain.lib.signal_schema import SignalResolvingError
from datachain.lib.utils import DataChainColumnError, DataChainError


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Cat(DataModel):
    name: str = ""


class _Dog(DataModel):
    name: str = ""


class _PetHolder(DataModel):
    pet: _Cat | _Dog


def test_ambiguous_union_field_names_arms(test_session):
    """Short path on an ambiguous union field lists matching arm paths in the error."""
    chain = dc.read_values(
        pet=[_Cat(name="tom")], output={"pet": _Cat | _Dog}, session=test_session
    )
    msg = r"ambiguous across union arms: pet\._Cat\.name, pet\._Dog\.name"
    with pytest.raises(SignalResolvingError, match=msg):
        chain.filter(C("pet.name") == "tom")
    with pytest.raises(SignalResolvingError, match=msg):
        chain.column("pet.name")
    with pytest.raises(ValueError, match="not found"):
        chain.column("ambiguous_missing")


def test_dotted_name_reads_a_model_field_and_double_underscore_writes_it(
    test_session,
):
    """Dotted paths read nested fields; ``__`` writes via ``mutate`` and ``C``."""
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    assert chain.to_values("m.a") == [1]
    assert chain.select("m.a").to_values("m.a") == [1]
    assert chain.select_except("m.a").to_values("m.b") == [""]
    assert chain.filter(C("m__a") == 1).count() == 1
    assert chain.mutate(m__a=2).to_values("m.a") == [2]


@pytest.mark.parametrize(
    ("op", "msg"),
    [
        (lambda c: c.select("m__a"), r"not found"),
        (lambda c: c.to_values("m__a"), r"not found"),
        (lambda c: c.select_except("m__a"), r"does not exist|not found"),
        (lambda c: c.merge(c, on="m__a"), r"Could not resolve|not found"),
        (lambda c: c.group_by(total=func.sum("m__a")), r"not found"),
    ],
    ids=["select", "to_values", "select_except", "merge", "func_sum"],
)
def test_double_underscore_rejected_in_read_apis(test_session, op, msg):
    """String read, merge, and func APIs reject ``m__a`` DB names."""
    chain = dc.read_values(m=[_Foo(a=1)], session=test_session)
    with pytest.raises(DataChainError, match=msg):
        op(chain)


def test_isnone_nested_union_short_path(test_session):
    """``func.isnone`` resolves nested union paths like ``holder.pet`` across arms."""
    chain = dc.read_values(
        id=[1, 2],
        holder=[_PetHolder(pet=_Cat(name="tom")), _Foo(a=1)],
        output={"id": int, "holder": _PetHolder | _Foo},
        session=test_session,
    )
    missing = chain.mutate(missing=func.isnone("holder.pet"))
    assert missing.order_by("id").to_values("missing") == [False, True]
    with pytest.raises(DataChainColumnError, match="multi-arm Union"):
        chain.filter(C("holder.pet") == 1)
    with pytest.raises(DataChainColumnError, match=r"Error for column holder\.pet"):
        chain.column("holder.pet")

    class _OptPetHolder(DataModel):
        pet: _Cat | _Dog | None = None

    opt = dc.read_values(
        id=[1, 2, 3, 4],
        holder=[
            _OptPetHolder(pet=_Cat(name="tom")),
            _OptPetHolder(pet=None),
            _Foo(a=1),
            None,
        ],
        output={"id": int, "holder": _OptPetHolder | _Foo | None},
        session=test_session,
    )
    assert opt.mutate(missing=func.isnone("holder.pet")).order_by("id").to_values(
        "missing"
    ) == [False, True, True, True]
    assert opt.filter(func.isnone("holder.pet")).order_by("id").to_values("id") == [
        2,
        3,
        4,
    ]


def test_count_nested_union_short_path(test_session):
    """``func.count`` counts present rows for a nested union short path."""
    chain = dc.read_values(
        id=[1, 2],
        holder=[_PetHolder(pet=_Cat(name="tom")), _Foo(a=1)],
        output={"id": int, "holder": _PetHolder | _Foo},
        session=test_session,
    )
    assert chain.group_by(n=func.count("holder.pet")).to_values("n") == [1]
    assert chain.filter(C("id") < 0).group_by(n=func.count("holder.pet")).to_values(
        "n"
    ) == [0]

    class _OptPetHolder(DataModel):
        pet: _Cat | _Dog | None = None

    opt = dc.read_values(
        id=[1, 2, 3, 4],
        holder=[
            _OptPetHolder(pet=_Cat(name="tom")),
            _OptPetHolder(pet=None),
            _Foo(a=1),
            None,
        ],
        output={"id": int, "holder": _OptPetHolder | _Foo | None},
        session=test_session,
    )
    assert opt.group_by(n=func.count("holder.pet")).to_values("n") == [1]


def test_union_signal_with_trailing_underscore(test_session):
    """A union signal named ``file_`` stays isolated from ``file`` and ``a__b``."""
    chain = dc.read_values(
        id=[1, 2],
        file=[_Foo(a=1, b="f"), _Foo(a=2, b="f2")],
        file_=[_Foo(a=1, b="x"), _Bar(x=2.5)],
        a__b=[10, 20],
        output={"id": int, "file": _Foo, "file_": _Foo | _Bar, "a__b": int},
        session=test_session,
    )
    assert dict(chain.select("file").schema) == {"file": _Foo}
    assert chain.group_by(n=func.count(), partition_by="file").order_by(
        "file.a"
    ).to_list("file.a", "n") == [(1, 1), (2, 1)]
    assert chain.mutate(f=C("file")).order_by("id").to_values("f") == [
        _Foo(a=1, b="f"),
        _Foo(a=2, b="f2"),
    ]
    assert chain.filter(C("file_.a") == 1).to_values("id") == [1]
    assert chain.mutate(file___a=9).order_by("id").to_values("file_") == [
        _Foo(a=9, b="x"),
        _Bar(x=2.5),
    ]
    assert chain.mutate(a__b=C("a__b") + 1).order_by("id").to_values("a__b") == [11, 21]
    roundtrip = dc.read_records(
        chain.select("id", "file_").order_by("id").to_records(),
        schema={"id": int, "file_": _Foo | _Bar},
        session=test_session,
    )
    assert roundtrip.order_by("id").to_values("file_") == [
        _Foo(a=1, b="x"),
        _Bar(x=2.5),
    ]


def test_merge_plain_model_right_key_rejected(test_session):
    """Merging on a right-side plain ``DataModel`` raises ``DatasetMergeError``."""
    left = dc.read_values(id=[1, 2], k=[1, 2], session=test_session)
    right = dc.read_values(id=[1], k=[_Foo(a=1)], session=test_session)
    with pytest.raises(DatasetMergeError, match="Cannot merge on"):
        left.merge(right, on="k")


@pytest.mark.parametrize("bad", ["file._a", "my.x"])
def test_nonexistent_dotted_paths_rejected(test_session, bad):
    """Nonexistent dotted paths are rejected by ``column()`` and ``merge(on=...)``."""
    trail = dc.read_values(
        id=[1],
        file=[_Foo(a=1, b="f")],
        file_=[_Foo(a=2, b="x")],
        my__x=[10],
        session=test_session,
    )
    with pytest.raises(ValueError, match="not found"):
        trail.column(bad)
    with pytest.raises(DatasetMergeError, match="not found"):
        trail.merge(trail, on=bad)


def test_group_by_nested_optional_model_groups(test_session):
    """``group_by`` on ``o`` keeps 3 groups while nested paths keep 2."""

    class _Inner(DataModel):
        x: int = 0

    class _Outer(DataModel):
        inner: _Inner | None = None
        y: int = 0

    chain = dc.read_values(
        id=[1, 2, 3],
        o=[_Outer(inner=_Inner(x=1), y=10), _Outer(inner=None, y=20), None],
        output={"id": int, "o": _Outer | None},
        session=test_session,
    )
    grouped_root = chain.group_by(cnt=func.count(), partition_by="o")
    assert {
        (o is None, None if o is None or o.inner is None else o.inner.x, cnt)
        for o, cnt in grouped_root.to_list("o", "cnt")
    } == {(True, None, 1), (False, None, 1), (False, 1, 1)}

    for key in ("o.inner", "o.inner.x"):
        grouped = chain.group_by(cnt=func.count(), partition_by=key)
        assert {
            (None if o is None or o.inner is None else o.inner.x, cnt)
            for o, cnt in grouped.to_list("o", "cnt")
        } == {(None, 2), (1, 1)}


def test_group_by_union_arm_field_keeps_other_arms_separate(test_session):
    """Partitioning by a single-arm field keeps distinct ``_Bar`` rows separate."""
    grouped = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=1), _Bar(x=2.0), _Bar(x=3.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).group_by(n=func.count(), partition_by=C("v.a"))
    assert sorted(grouped.to_list("v", "n"), key=repr) == sorted(
        [(_Foo(a=1), 1), (_Bar(x=2.0), 1), (_Bar(x=3.0), 1)], key=repr
    )


def test_order_by_optional_model_root(test_session):
    """Ordering by an optional model returns expected values without exposing tags."""
    chain = dc.read_values(
        id=[1, 2],
        m=[_Foo(a=2), None],
        output={"id": int, "m": _Foo | None},
        session=test_session,
    )
    rows = chain.order_by("m").to_list("id", "m")
    assert rows == [(1, _Foo(a=2)), (2, None)]


@pytest.mark.parametrize("part", ["v.a", C("v.a")], ids=["str", "col"])
def test_window_partition_over_union_column_ref(test_session, part):
    """Window ``partition_by`` accepts union arm paths as strings or ``C(...)``."""
    union_chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Foo(a=5), _Bar(x=1.0), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    )
    w = func.window(partition_by=part, order_by="id")
    assert (
        union_chain.mutate(rn=func.row_number().over(w)).order_by("id").to_values("rn")
    ) == [1, 1, 2]


def test_union_shorthand_mixed_scalar_and_model_rejected(test_session):
    """Shorthand ``u.v`` is ambiguous when one arm is scalar and another is a model."""

    class _ScalarA(DataModel):
        v: int = 0

    class _ModelA(DataModel):
        v: _Bar = Field(default_factory=_Bar)

    mixed_kind = dc.read_values(
        id=[1, 2],
        u=[_ScalarA(v=1), _ModelA(v=_Bar(x=2.0))],
        output={"id": int, "u": _ScalarA | _ModelA},
        session=test_session,
    )
    with pytest.raises(SignalResolvingError, match="ambiguous"):
        mixed_kind.column("u.v")


def test_outer_merge_hides_nested_hidden_fields_in_pandas(test_session):
    """Outer merge keeps nested ``_hidden_fields`` and internal type tags hidden."""

    class _WithHiddenOpt(DataModel):
        _hidden_fields = ["priv"]  # noqa: RUF012
        visible: int = 1
        priv: _Bar | None = None

    left = dc.read_values(id=[1, 2], session=test_session)
    right = dc.read_values(
        id=[1],
        file=[File(path="a.jpg")],
        rec=[_WithHiddenOpt(visible=1, priv=_Bar(x=2.0))],
        session=test_session,
    )
    merged = left.merge(right, on="id", inner=False)
    cols = set(merged.to_pandas(flatten=True, include_hidden=False).columns)
    assert "file.source" not in cols
    assert all("priv" not in col and "_type_tag" not in col for col in cols)


@pytest.mark.parametrize(
    "op",
    [
        lambda c: c.select("u._type_tag"),
        lambda c: c.select("u___type_tag"),
        lambda c: c.select_except("u._type_tag"),
    ],
    ids=["select_dot", "select_col", "select_except"],
)
def test_type_tag_columns_rejected_in_select(test_session, op):
    """Internal type-tag columns cannot be selected or excluded via ``select``."""

    class _ScalarA(DataModel):
        v: int = 0

    class _ModelA(DataModel):
        v: _Bar = Field(default_factory=_Bar)

    mixed_kind = dc.read_values(
        id=[1, 2],
        u=[_ScalarA(v=1), _ModelA(v=_Bar(x=2.0))],
        output={"id": int, "u": _ScalarA | _ModelA},
        session=test_session,
    )
    with pytest.raises(DataChainError, match=r"_type_tag|type tag"):
        op(mixed_kind)
