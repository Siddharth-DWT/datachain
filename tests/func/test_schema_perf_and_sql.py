"""Observable scale, SQL-growth, and shared-expression tests for schemas/queries."""

from typing import Any

from pydantic import create_model

import datachain as dc
from datachain import C, DataModel, func


def _make_wide_model(name: str = "_WideModel200") -> type[DataModel]:
    fields: dict[str, Any] = {f"f_{i}": (int, 0) for i in range(200)}
    return create_model(name, __base__=DataModel, **fields)


def test_deep_nested_union_schema_roundtrip(test_session):
    """12-level nested union ``DataModel`` builds, persists, and reads back cleanly."""

    class _Alt(DataModel):
        y: int = 0

    curr: type[DataModel] = type(
        "_Base0", (DataModel,), {"__annotations__": {"x": int}}
    )
    for depth in range(1, 13):
        curr = create_model(
            f"_ChainNode{depth}",
            __base__=DataModel,
            next=(curr | _Alt, ...),
            leaf=(int, 0),
        )

    chain = dc.read_values(
        id=[1],
        root=[curr(next=_Alt(y=1), leaf=7)],
        output={"id": int, "root": curr},
        session=test_session,
    )
    assert chain.to_values("root.leaf") == [7]
    saved = chain.save("deep_nested_union")
    assert saved.to_values("root.leaf") == [7]


def test_wide_schema_interleaved_filter_mutate_succeeds(test_session):
    """Interleaving 10 ``filter`` and ``mutate`` calls on a 200-field model succeeds."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)

    cur = chain
    for i in range(10):
        cur = cur.filter(C("id") > 0).mutate(**{f"m_{i}": C(f"w.f_{i}") + 1})
    assert cur.order_by("id").to_values("m_9") == [1, 1]


def test_wide_schema_forty_chained_mutates_succeeds(test_session):
    """Chaining 40 ``mutate()`` calls on a 200-field model executes under SQL limits."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)

    forty_mutates = chain
    for i in range(40):
        forty_mutates = forty_mutates.mutate(**{f"m_{i}": C(f"w.f_{i}") + 1})
    assert forty_mutates.order_by("id").to_values("m_39") == [1, 1]


def test_narrow_schema_eighty_chained_mutates_succeeds(test_session):
    """Chaining 80 ``mutate()`` calls on a narrow chain avoids subquery limits."""
    chain = dc.read_values(id=[1, 2], x=[0, 1], session=test_session)
    for _ in range(80):
        chain = chain.mutate(x=C("x") + 1)
    assert chain.order_by("id").to_values("x") == [80, 81]


def test_wide_schema_filter_order_distinct_merge_iter(test_session):
    """Running filter, order, distinct, and outer merge on a 200-field model works."""
    wide = _make_wide_model()
    chain = dc.read_values(id=[1, 2], w=[wide(), wide()], session=test_session)
    other = dc.read_values(id=[1], extra=["ok"], session=test_session)

    hot = (
        chain.filter(C("id") > 0)
        .order_by("id")
        .distinct("id")
        .merge(other, on="id", inner=False)
    )
    rows = sorted(hot.to_iter("id", "extra"), key=lambda r: r[0])
    assert rows == [(1, "ok"), (2, None)]


def test_shared_dag_end_to_end_execution(test_session):
    """Shared-subexpression DAG expressions (depth 4) evaluate and persist cleanly."""
    chain = dc.read_values(x=[1, 2], y=[1, 2], session=test_session)
    expr = C("x") + 1
    for _ in range(4):
        expr = func.greatest(expr, expr)
    if_expr = func.greatest(C("x"), 0)
    for _ in range(4):
        if_expr = func.ifelse(C("x") > 0, if_expr, if_expr)
    cast_expr = C("x")
    for _ in range(4):
        cast_expr = func.cast(cast_expr, int)
    arith_expr = C("x") / C("y")
    for _ in range(4):
        arith_expr = arith_expr + arith_expr
    sub_expr = C("x")
    for _ in range(4):
        sub_expr = sub_expr - sub_expr

    out = (
        chain.filter(sub_expr == 0)
        .mutate(
            y_g=expr + 1,
            y_if=if_expr,
            y_cast=cast_expr,
            y_arith=arith_expr,
            y_sub=sub_expr,
        )
        .save("shared_dag_exec")
    )
    assert out.order_by("x").to_list("y_g", "y_if", "y_cast", "y_arith", "y_sub") == [
        (3, 1, 1, 16.0, 0),
        (4, 2, 2, 16.0, 0),
    ]


def test_shared_dag_depth_64_schema_build(test_session):
    """Schema type inference stays linear over depth-64 shared-subexpression DAGs."""
    chain = dc.read_values(x=[1, 2], y=[1, 2], session=test_session)
    expr = C("x") + 1
    for _ in range(64):
        expr = func.greatest(expr, expr)
    if_expr = func.greatest(C("x"), 0)
    for _ in range(64):
        if_expr = func.ifelse(C("x") > 0, if_expr, if_expr)
    cast_expr = C("x")
    for _ in range(64):
        cast_expr = func.cast(cast_expr, int)
    arith_expr = C("x") / C("y")
    for _ in range(64):
        arith_expr = arith_expr + arith_expr
    sub_expr = C("x")
    for _ in range(64):
        sub_expr = sub_expr - sub_expr

    out = chain.filter(sub_expr == 0).mutate(
        y_g=expr + 1,
        y_if=if_expr,
        y_cast=cast_expr,
        y_arith=arith_expr,
        y_sub=sub_expr,
    )
    assert out.schema["y_g"] is int
    assert out.schema["y_if"] is int
    assert out.schema["y_cast"] is int
    assert out.schema["y_arith"] is float
    assert out.schema["y_sub"] is int
