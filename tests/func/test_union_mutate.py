"""User-scenario tests for ``mutate()`` over unions, optionals, and strict types."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func
from datachain.lib.utils import DataChainColumnError


class _Foo(DataModel):
    a: int = 0
    b: str = ""


class _Bar(DataModel):
    x: float = 0.0


class _Holder(DataModel):
    id: int = 0
    payload: str | int = 0


def test_mutate_union_arms(test_session):
    """Mutating individual union arms ``v__int`` and ``v__str`` updates active rows."""
    chain = dc.read_values(
        id=[1, 2, 3],
        v=[1, "a", None],
        output={"id": int, "v": int | str | None},
        session=test_session,
    )
    assert chain.mutate(x=C("v.int")).schema["x"] == int | None
    updated = chain.mutate(
        v__int=C("v.int") + 4,
        v__str=func.string.replace("v.str", "a", "A"),
    )
    updated.save("u_mutate_arms")
    reloaded = dc.read_dataset("u_mutate_arms", session=test_session)
    assert reloaded.order_by("id").to_values("v") == [5, "A", None]
    assert reloaded.order_by("id").to_values("v.int") == [5, None, None]
    assert reloaded.filter(C("v.int") == 5).count() == 1


def test_mutate_optional_model_leaves_none_rows(test_session):
    """Mutating nested fields of an optional model leaves ``None`` rows unchanged."""

    class _WithTags(DataModel):
        b: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        foo=[_WithTags(b="old", tags=["x"]), None],
        new_tags=[["y"], ["z"]],
        output={"id": int, "foo": _WithTags | None, "new_tags": list[str]},
        session=test_session,
    ).mutate(foo__b="new", foo__tags=C("new_tags"))
    chain.save("u_mutate_opt_model")
    reloaded = dc.read_dataset("u_mutate_opt_model", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        _WithTags(b="new", tags=["y"]),
        None,
    ]
    assert reloaded.filter(C("foo.b") == "new").count() == 1


def test_mutate_union_field_short_path(test_session):
    """Mutating via unique field shorthand ``v__a=5`` updates matching ``_Foo`` rows."""
    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        output={"id": int, "v": _Foo | _Bar},
        session=test_session,
    ).mutate(v__a=5)
    assert chain.order_by("id").to_values("v.a") == [5, None]
    assert chain.order_by("id").to_values("v") == [_Foo(a=5), _Bar(x=2.0)]
    assert chain.filter(C("v.a") == 5).count() == 1


def test_mutate_optional_model_expressions(test_session):
    """Nested ``mutate`` allows same-parent exprs and writing into ``Optional``."""

    class _Opt(DataModel):
        a: int = 0
        b: str = ""
        opt: int | None = None

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old", opt=99)],
        other=[_Foo(a=20, b="other"), None],
        output={"id": int, "g": int, "foo": _Opt | None, "other": _Foo | None},
        session=test_session,
    )
    chain.mutate(
        foo__a=C("foo.a") + 1,
        foo__b=func.string.replace("foo.b", "o", "O"),
    ).save("u_mutate_opt_expr")
    reloaded = dc.read_dataset("u_mutate_opt_expr", session=test_session)
    assert reloaded.order_by("id").to_values("foo") == [
        None,
        _Opt(a=11, b="Old", opt=99),
    ]

    assert chain.mutate(foo__opt=C("foo.a") + 1).order_by("id").to_values(
        "foo.opt"
    ) == [None, 11]
    assert chain.mutate(foo__opt=func.string.length("foo.b")).order_by("id").to_values(
        "foo.opt"
    ) == [None, 3]

    # Note: aligning ClickHouse first_value with SQLite RESPECT NULLS on leading NULL
    # may require a companion Studio change.
    w = func.window(partition_by="g", order_by="id")
    win = chain.mutate(foo__opt=func.first("foo.a").over(w))
    win.save("u_mutate_opt_win")
    assert dc.read_dataset("u_mutate_opt_win", session=test_session).order_by(
        "id"
    ).to_values("foo") == [None, _Opt(a=10, b="old", opt=None)]

    plain = dc.read_values(
        id=[1],
        foo=[_Opt(a=10, b="old", opt=1)],
        output={"id": int, "foo": _Opt},
        session=test_session,
    )
    assert chain.mutate(foo__opt=5).order_by("id").to_values("foo") == [
        None,
        _Opt(a=10, b="old", opt=5),
    ]
    assert plain.mutate(foo__opt=5).to_values("foo") == [_Opt(a=10, b="old", opt=5)]


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c, w: c.mutate(foo__a=C("other.a") + 1),
        lambda c, w: c.mutate(foo__a=C("other.a")),
        lambda c, w: c.mutate(foo__b=func.string.replace("other.b", "o", "O")),
        lambda c, w: c.mutate(foo__a=func.first("foo.a").over(w)),
    ],
    ids=["other_arith", "other_col", "other_str", "window_first"],
)
def test_mutate_optional_model_rejects_nullable_write_to_required_field(
    test_session, bad_call
):
    """Writing potentially nullable expressions into required nested fields raises."""

    class _Opt(DataModel):
        a: int = 0
        b: str = ""

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        foo=[None, _Opt(a=10, b="old")],
        other=[_Foo(a=20, b="other"), None],
        output={"id": int, "g": int, "foo": _Opt | None, "other": _Foo | None},
        session=test_session,
    )
    w = func.window(partition_by="g", order_by="id")
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        bad_call(chain, w)


def test_mutate_optional_model_rejects_incompatible_scalar_type(test_session):
    """Writing an incompatible string into ``Optional[int]`` nested field raises."""

    class _Opt(DataModel):
        opt: int | None = None

    plain = dc.read_values(
        id=[1], foo=[_Opt(opt=1)], output={"id": int, "foo": _Opt}, session=test_session
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        plain.mutate(foo__opt="bad")


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c: c.mutate(v=C("w"), v__int=5),
        lambda c: c.mutate(v__int=5, v=C("w")),
        lambda c: c.mutate(v=10, v__int=5),
        lambda c: c.mutate(x=C("v"), v__int=5),
        lambda c: c.mutate(o=10, o__inner__a=5),
    ],
    ids=["parent_first", "field_first", "scalar_parent", "rename_and_field", "nested"],
)
def test_mutate_rejects_overlapping_parent_and_field(test_session, bad_call):
    """Single ``mutate()`` rejects modifying both a parent signal and its field."""

    class _Outer(DataModel):
        inner: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2],
        v=[1, "x"],
        w=["y", 2],
        o=[_Outer(inner=_Foo(a=1)), _Outer()],
        output={"id": int, "v": int | str, "w": int | str, "o": _Outer},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="chain two mutate"):
        bad_call(chain)
    assert chain.mutate(v=C("w")).mutate(v__int=5).order_by("id").to_values("v") == [
        "y",
        5,
    ]


@pytest.mark.parametrize(
    "copy_path",
    ["v._Foo", "o.inner", "h.payload", "w.leaf"],
    ids=["union_arm", "opt_model", "opt_union_field", "opt_nested_union"],
)
def test_mutate_rejects_copying_model_or_union_out_of_tagged_parent(
    test_session, copy_path
):
    """Extracting a model or union out of an optional or union parent raises."""

    class _Outer(DataModel):
        inner: _Foo = Field(default_factory=_Foo)

    class _Wrap(DataModel):
        leaf: _Foo | None = None

    chain = dc.read_values(
        id=[1, 2],
        v=[_Foo(a=1), _Bar(x=2.0)],
        o=[_Outer(inner=_Foo(a=3)), None],
        h=[_Holder(id=1, payload=10), None],
        w=[_Wrap(leaf=_Foo(a=5)), None],
        output={
            "id": int,
            "v": _Foo | _Bar,
            "o": _Outer | None,
            "h": _Holder | None,
            "w": _Wrap | None,
        },
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="copy its scalar fields"):
        chain.mutate(res=C(copy_path))


def test_mutate_allows_copying_nested_model_out_of_plain_parent(test_session):
    """Copying a plain nested model out of a non-optional parent succeeds."""

    class _Outer(DataModel):
        inner: _Foo = Field(default_factory=_Foo)

    plain = dc.read_values(
        id=[1],
        o=[_Outer(inner=_Foo(a=3))],
        output={"id": int, "o": _Outer},
        session=test_session,
    )
    assert plain.mutate(f=C("o.inner")).to_values("f") == [_Foo(a=3)]


@pytest.mark.parametrize(
    "bad_tag",
    [{"v___type_tag": "str"}, {"o___type_tag": "present"}],
    ids=["union_tag", "opt_tag"],
)
def test_mutate_rejects_type_tag_columns(test_session, bad_tag):
    """Mutating internal ``___type_tag`` columns is rejected."""

    class _Leaf(DataModel):
        a: int
        b: str = "x"

    class _Wrap(DataModel):
        leaf: _Leaf | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Leaf(a=10), _Bar(x=2.0), _Leaf(a=20)],
        o=[_Wrap(leaf=_Leaf(a=5)), _Wrap(leaf=None), None],
        output={"id": int, "v": _Leaf | _Bar, "o": _Wrap | None},
        session=test_session,
    )
    with pytest.raises(DataChainColumnError, match="type tag column"):
        chain.mutate(**bad_tag)


def test_mutate_cross_arm_expressions_keep_nullable_types(test_session):
    """Expressions over union-arm or optional fields keep nullable result types."""

    class _Leaf(DataModel):
        a: int
        b: str = "x"

    class _Wrap(DataModel):
        leaf: _Leaf | None = None

    chain = dc.read_values(
        id=[1, 2, 3],
        v=[_Leaf(a=10), _Bar(x=2.0), _Leaf(a=20)],
        o=[_Wrap(leaf=_Leaf(a=5)), _Wrap(leaf=None), None],
        output={"id": int, "v": _Leaf | _Bar, "o": _Wrap | None},
        session=test_session,
    )
    out = chain.mutate(
        v_str=func.cast("v._Leaf.a", str),
        v_pick=func.ifelse(C("v._Leaf.a") > 15, "hi", "lo"),
        o_best=func.greatest("o.leaf.a", 7),
    ).order_by("id")
    assert out.schema["v_str"] == str | None
    assert out.schema["o_best"] == int | None
    assert out.to_list("v_str", "v_pick", "o_best") == [
        ("10", "lo", 7),
        (None, "lo", None),
        ("20", "hi", None),
    ]


def test_mutate_rejects_incompatible_nested_container(test_session):
    """Copying a container from another model into a nested field raises."""

    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    class _OtherDoc(DataModel):
        tags: list[str] = Field(default_factory=list)

    doc_chain = dc.read_values(
        id=[1, 2],
        doc=[None, _Doc(title="hi", tags=[])],
        other=[_OtherDoc(tags=["z"]), _OtherDoc(tags=["w"])],
        output={"id": int, "doc": _Doc | None, "other": _OtherDoc | None},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        doc_chain.mutate(doc__tags=C("other.tags"))


@pytest.mark.parametrize(
    "bad_call",
    [
        lambda c: c.mutate(doc__title=func.array.get_element("doc.tags", 0)),
        lambda c: c.mutate(doc__title=func.array.get_element("tags", 0)),
        lambda c: c.mutate(outer__doc__title=func.array.get_element("tags", 0)),
    ],
    ids=["same_doc_tags", "top_tags", "nested_outer_tags"],
)
def test_mutate_array_get_element_rejected_for_required_field(test_session, bad_call):
    """Writing nullable ``array.get_element`` into a required string field raises."""

    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    class _OuterDoc(DataModel):
        doc: _Doc
        n: int = 0

    chain = dc.read_values(
        id=[1, 2],
        tags=[["a"], []],
        doc=[_Doc(title="x"), _Doc(title="y")],
        outer=[
            _OuterDoc(doc=_Doc(title="x"), n=1),
            _OuterDoc(doc=_Doc(title="y"), n=2),
        ],
        output={
            "id": int,
            "tags": list[str],
            "doc": _Doc | None,
            "outer": _OuterDoc | None,
        },
        session=test_session,
    )
    with pytest.raises(ValueError, match="Altering nested column type is not allowed"):
        bad_call(chain)


def test_mutate_array_get_element_allowed_for_optional_field(test_session):
    """Writing nullable ``array.get_element`` into ``str | None`` fields succeeds."""

    class _Doc(DataModel):
        title: str = ""
        opt_title: str | None = None
        tags: list[str] = Field(default_factory=list)

    class _OuterDoc(DataModel):
        doc: _Doc
        n: int = 0

    chain = dc.read_values(
        id=[1, 2],
        tags=[["a"], []],
        doc=[_Doc(title="x"), _Doc(title="y")],
        outer=[
            _OuterDoc(doc=_Doc(title="x"), n=1),
            _OuterDoc(doc=_Doc(title="y"), n=2),
        ],
        output={
            "id": int,
            "tags": list[str],
            "doc": _Doc | None,
            "outer": _OuterDoc | None,
        },
        session=test_session,
    )
    updated = chain.mutate(
        doc__opt_title=func.array.get_element("tags", 0),
        outer__doc__opt_title=func.array.get_element("tags", 0),
    )
    assert updated.order_by("id").to_list("id", "doc", "outer") == [
        (
            1,
            _Doc(title="x", opt_title="a", tags=[]),
            _OuterDoc(doc=_Doc(title="x", opt_title="a", tags=[]), n=1),
        ),
        (
            2,
            _Doc(title="y", opt_title=None, tags=[]),
            _OuterDoc(doc=_Doc(title="y", opt_title=None, tags=[]), n=2),
        ),
    ]


def test_mutate_rejects_duplicate_source_rename(test_session):
    """Renaming the same source column into two targets in one ``mutate()`` raises."""
    scalar_pair = dc.read_values(id=[1, 2], a=[10, 20], session=test_session)
    with pytest.raises(DataChainColumnError, match=r"rename|already"):
        scalar_pair.mutate(b=C("a"), c=C("a"))


def test_mutate_rejects_single_call_overwrite_rename(test_session):
    """Overwriting ``a`` while also renaming ``b=C('a')`` in one ``mutate()`` raises."""
    scalar_pair = dc.read_values(id=[1, 2], a=[10, 20], session=test_session)
    with pytest.raises(DataChainColumnError, match=r"rename|already"):
        scalar_pair.mutate(a=99, b=C("a"))
