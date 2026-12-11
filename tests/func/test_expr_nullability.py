"""User-scenario tests for expression nullability propagation and list widening."""

import pytest
from pydantic import Field

import datachain as dc
from datachain import C, DataModel, func


@pytest.fixture
def nullable_rows(test_session):
    """Dataset with nullable string, int, float, array, and boolean inputs."""
    return dc.read_values(
        id=[1, 2],
        text=["a b", None],
        score=[5, None],
        flt=[1.5, None],
        arr=[[1, None], [2, 3]],
        flag=[True, False],
        output={
            "id": int,
            "text": str | None,
            "score": int | None,
            "flt": float | None,
            "arr": list[int | None],
            "flag": bool,
        },
        session=test_session,
    )


@pytest.mark.parametrize(
    ("expr", "expected_type", "expected"),
    [
        (
            lambda: func.array.get_element(func.string.split("text", " "), 0),
            str | None,
            ["a", None],
        ),
        (
            lambda: func.greatest(C("score") + 1, 0),  # type: ignore[arg-type]
            int | None,
            [6, None],
        ),
        (
            lambda: func.least(C("score") + 1, 10),  # type: ignore[arg-type]
            int | None,
            [6, None],
        ),
        (
            lambda: func.greatest(C("flt") + 0.5, 0.0),  # type: ignore[arg-type]
            float | None,
            [2.0, None],
        ),
        (lambda: func.array.get_element("arr", 1), int | None, [None, 3]),
        (lambda: func.array.get_element("arr", 1) + 1, int | None, [None, 4]),
        (
            lambda: func.cast(
                func.string.length(
                    func.array.get_element(func.string.split("text", " "), 0)
                ),
                str,
            ),
            str | None,
            ["1", None],
        ),
        (lambda: func.not_(func.isnone("text")), bool, [True, False]),
        (lambda: func.ifelse(func.isnone("text"), 0, 1), int, [1, 0]),
        (lambda: func.greatest(C("flt"), C("score")), float | None, [5.0, None]),
        (
            lambda: func.case((C("flag"), C("score")), else_=1.0),
            float | None,
            [5.0, 1.0],
        ),
    ],
    ids=[
        "first_word",
        "greatest",
        "least",
        "flt_greatest",
        "get_element",
        "get_element_plus",
        "word_len_cast",
        "not_isnone",
        "ifelse_isnone",
        "mixed_greatest",
        "mixed_case",
    ],
)
def test_func_nullability_propagates_scalar_exprs(
    nullable_rows, expr, expected_type, expected
):
    """Scalar, array, cast, and conditional funcs propagate nullability accurately."""
    out = nullable_rows.mutate(out=expr())
    assert out.schema["out"] == expected_type
    assert out.save("func_nullable_prop").order_by("id").to_values("out") == expected


def test_func_window_first_over_optional_model_nullability(test_session):
    """Window ``first()`` over an optional model field yields nullable results."""

    class _Doc(DataModel):
        title: str = ""
        tags: list[str] = Field(default_factory=list)

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        doc=[None, _Doc(title="hello", tags=["x", "y"])],
        output={"id": int, "g": int, "doc": _Doc | None},
        session=test_session,
    )
    # Note: aligning ClickHouse first_value with SQLite RESPECT NULLS on leading NULL
    # may require a companion Studio change.
    w = func.window(partition_by="g", order_by="id")
    out = chain.mutate(
        win_len=func.string.length(func.first("doc.title").over(w)),
        tag_win_len=func.array.length(func.first("doc.tags").over(w)),
    )
    assert out.schema["win_len"] == int | None
    assert out.schema["tag_win_len"] == int | None
    assert out.order_by("id").to_values("win_len") == [None, None]


def test_func_collect_preserves_element_nullability(test_session):
    """``func.collect`` preserves element nullability and ``get_element`` unwraps it."""

    class _Doc(DataModel):
        title: str = ""

    chain = dc.read_values(
        id=[1, 2],
        g=[1, 1],
        text=["a b", None],
        doc=[None, _Doc(title="hello")],
        output={"id": int, "g": int, "text": str | None, "doc": _Doc | None},
        session=test_session,
    )
    grouped = chain.group_by(
        c_len=func.array.length(func.collect("text")),
        c_first=func.array.get_element(func.collect("text"), 0),
        c_big=func.greatest(func.count("text"), 0),
        titles=func.collect("doc.title"),
        first_title=func.array.get_element(func.collect("doc.title"), 0),
        lengths=func.collect(func.string.length("text")),
        partition_by="g",
    )
    assert grouped.schema["c_len"] is int
    assert grouped.schema["c_first"] == str | None
    assert grouped.schema["c_big"] is int
    assert grouped.schema["titles"] == list[str | None]
    assert grouped.schema["first_title"] == str | None
    assert grouped.schema["lengths"] == list[int | None]
    c_len, c_first, c_big, titles = grouped.to_list(
        "c_len", "c_first", "c_big", "titles"
    )[0]
    assert c_len == 2
    assert c_first in {"a b", None}
    assert c_big == 1
    assert set(titles) == {None, "hello"}


def test_func_boolean_nullability_and_is_none(test_session):
    """``is_(None)`` and ``isnot(None)`` return ``bool``; ``not_`` stays nullable."""
    bool_chain = dc.read_values(
        id=[1, 2, 3],
        flag=[True, False, None],
        output={"id": int, "flag": bool | None},
        session=test_session,
    ).mutate(
        inv=func.not_(C("flag") == True),  # noqa: E712
        is_n=C("flag").is_(None),
        is_not_n=C("flag").isnot(None),
    )
    assert bool_chain.schema["inv"] == bool | None
    assert bool_chain.schema["is_n"] is bool
    assert bool_chain.schema["is_not_n"] is bool
    assert bool_chain.order_by("id").to_list("inv", "is_n", "is_not_n") == [
        (False, False, True),
        (True, False, True),
        (None, True, False),
    ]


def test_group_by_expr_preserves_nullability(test_session):
    """Grouping by a nullable arithmetic expression yields a nullable group key."""
    expr_grouped = (
        dc.read_values(
            id=[1, 2],
            x=[1, None],
            output={"id": int, "x": int | None},
            session=test_session,
        )
        .group_by(n=func.count(), partition_by=1 + C("x"))
        .order_by("gr_0")
    )
    assert expr_grouped.schema["gr_0"] == int | None
    assert sorted(
        expr_grouped.to_list("gr_0", "n"),
        key=lambda r: (r[0] is None, r[0]),
    ) == [(2, 1), (None, 1)]


def test_arithmetic_three_operands_infers_type(test_session):
    """Chained 3-operand ``+`` and ``*`` infer required vs nullable numeric types."""
    chain = dc.read_values(
        id=[1, 2],
        x=[2, 3],
        y=[3, 4],
        z=[4, 5],
        opt=[10, None],
        output={"id": int, "x": int, "y": int, "z": int, "opt": int | None},
        session=test_session,
    ).mutate(
        sum3=C("x") + C("y") + C("z"),
        prod3=C("x") * C("y") * C("z"),
        opt_sum3=C("x") + C("y") + C("opt"),
        opt_prod3=C("x") * C("y") * C("opt"),
    )
    assert chain.schema["sum3"] is int
    assert chain.schema["prod3"] is int
    assert chain.schema["opt_sum3"] == int | None
    assert chain.schema["opt_prod3"] == int | None
    assert chain.order_by("id").to_list("sum3", "prod3", "opt_sum3", "opt_prod3") == [
        (9, 24, 15, 60),
        (12, 60, None, None),
    ]


def test_union_widens_optional_list_elements(test_session):
    """Dataset ``union()`` widens ``list[int]`` and ``list[int | None]`` cleanly."""
    left = dc.read_values(
        id=[1], xs=[[1, 2]], output={"id": int, "xs": list[int]}, session=test_session
    )
    right = dc.read_values(
        id=[2],
        xs=[[1, None]],
        output={"id": int, "xs": list[int | None]},
        session=test_session,
    )
    unioned = left.union(right)
    assert unioned.schema["xs"] == list[int | None]
    assert unioned.order_by("id").to_list("id", "xs") == [(1, [1, 2]), (2, [1, None])]
