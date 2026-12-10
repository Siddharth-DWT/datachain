import pytest
import sqlalchemy as sa

import datachain as dc
from datachain import func
from datachain.lib.dc import DatasetMergeError


@pytest.mark.parametrize(
    ("mode", "norm", "left_ids", "right_ids", "fail_side"),
    [
        ("many_to_one", "many_to_one", [1, 1, 2], [1, 2, 3], None),
        ("m:1", "many_to_one", [1, 1, 2], [1, 2, 3], None),
        ("many_to_one", "many_to_one", [1, 2], [1, 1, 2], "right"),
        ("m:1", "many_to_one", [1, 2], [1, 1, 2], "right"),
        ("one_to_many", "one_to_many", [1, 2], [1, 1, 2], None),
        ("1:m", "one_to_many", [1, 2], [1, 1, 2], None),
        ("one_to_many", "one_to_many", [1, 1, 2], [1, 2], "left"),
        ("1:m", "one_to_many", [1, 1, 2], [1, 2], "left"),
        ("one_to_one", "one_to_one", [1, 2], [1, 2], None),
        ("1:1", "one_to_one", [1, 2], [1, 2], None),
        ("one_to_one", "one_to_one", [1, 1], [1, 2], "left"),
        ("1:1", "one_to_one", [1, 2], [1, 1], "right"),
    ],
)
def test_merge_validate_cardinality_matrix(
    test_session, mode, norm, left_ids, right_ids, fail_side
):
    left = dc.read_values(
        id=left_ids, lval=[f"l{i}" for i in range(len(left_ids))], session=test_session
    )
    right = dc.read_values(
        id=right_ids,
        rval=[f"r{i}" for i in range(len(right_ids))],
        session=test_session,
    )
    merged = left.merge(right, on="id", inner=True, validate=mode)

    if fail_side is None:
        assert len(merged.to_list()) == sum(
            1 for lid in left_ids for rid in right_ids if lid == rid
        )
    else:
        with pytest.raises(DatasetMergeError) as exc_info:
            merged.to_list()
        msg = str(exc_info.value)
        assert fail_side in msg
        assert "id" in msg
        assert norm in msg


def test_merge_validate_right_on_and_composite_keys(test_session):
    left = dc.read_values(lid=[1, 2], session=test_session)
    right = dc.read_values(rid=[1, 1], session=test_session)
    with pytest.raises(DatasetMergeError) as exc_info:
        left.merge(right, on="lid", right_on="rid", validate="m:1").to_list()
    msg = str(exc_info.value)
    assert all(tok in msg for tok in ("right", "lid", "rid"))

    l_comp = dc.read_values(
        task_name=["t1", "t1", "t2"],
        harbor_checksum=["h1", "h1", "h2"],
        trial=[1, 2, 1],
        session=test_session,
    )
    r_unique = dc.read_values(
        task_name=["t1", "t1", "t2"],
        harbor_checksum=["h1", "h9", "h2"],
        meta=["m1", "m1b", "m2"],
        session=test_session,
    )
    assert (
        len(
            l_comp.merge(
                r_unique,
                on=["task_name", "harbor_checksum"],
                inner=True,
                validate="m:1",
            ).to_list()
        )
        == 3
    )

    r_dup = dc.read_values(
        task_name=["t1", "t1", "t2"],
        harbor_checksum=["h1", "h1", "h2"],
        session=test_session,
    )
    with pytest.raises(DatasetMergeError) as comp_exc:
        l_comp.merge(
            r_dup, on=["task_name", "harbor_checksum"], validate="m:1"
        ).to_list()
    assert "task_name" in str(comp_exc.value)
    assert "harbor_checksum" in str(comp_exc.value)


def test_merge_validate_func_and_sqlalchemy_expression_keys(test_session):
    left = dc.read_values(
        path=["dir/a.txt", "dir/a.txt", "dir/b.txt"],
        trial=[1, 2, 1],
        session=test_session,
    )
    right_unique = dc.read_values(
        path=["other/a.json", "other/b.json"],
        label=["la", "lb"],
        session=test_session,
    )
    expected = [
        ("dir/a.txt", 1, "other/a.json", "la"),
        ("dir/a.txt", 2, "other/a.json", "la"),
        ("dir/b.txt", 1, "other/b.json", "lb"),
    ]
    for kwargs in (
        {"on": func.path.file_stem("path"), "right_on": func.path.file_stem("path")},
        {"on": func.path.file_stem("path")},
    ):
        rows = (
            left.merge(right_unique, inner=True, validate="m:1", **kwargs)
            .order_by("path", "trial")
            .to_list()
        )
        assert rows == expected

    right_dup = dc.read_values(path=["d1/a.json", "d2/a.yaml"], session=test_session)
    with pytest.raises(DatasetMergeError, match=r"file_stem\(\).*right"):
        left.merge(
            right_dup,
            on=func.path.file_stem("path"),
            right_on=func.path.file_stem("path"),
            validate="m:1",
        ).to_list()

    # NullType SQLAlchemy expression and implicit right_on ColumnExpr.
    l_code = dc.read_values(code=["aa1", "bb2"], k=[1, 2], session=test_session)
    r_code = dc.read_values(code=["xx1", "yy2"], k=[1, 2], session=test_session)
    r_code_dup = dc.read_values(code=["xx1", "zz1"], k=[1, 2], session=test_session)
    assert (
        l_code.merge(
            r_code,
            on=sa.func.substr(l_code.c("code"), 3, 1),
            right_on=sa.func.substr(r_code.c("code"), 3, 1),
            inner=True,
            validate="1:1",
        )
        .order_by("code")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]

    with pytest.raises(DatasetMergeError, match="right"):
        l_code.merge(
            r_code_dup,
            on=sa.func.substr(l_code.c("code"), 3, 1),
            right_on=sa.func.substr(r_code_dup.c("code"), 3, 1),
            validate="m:1",
        ).to_list()

    assert (
        l_code.merge(r_code, on=l_code.c("k") + 1, inner=True, validate="1:1")
        .order_by("k")
        .to_list()
    ) == [("aa1", 1, "xx1", 1), ("bb2", 2, "yy2", 2)]


@pytest.mark.parametrize(
    ("mode", "right_ids", "should_fail"),
    [
        ("m:1", [1, 2, 3], False),
        ("m:1", [1, 1, 2], True),
        ("1:1", [1, 2], False),
    ],
)
def test_merge_validate_lazy_single_execution_of_upstream_udf(
    test_session, mode, right_ids, should_fail
):
    left_calls: list[int] = []
    right_calls: list[int] = []

    def enrich_left(id: int) -> str:
        left_calls.append(id)
        return f"l_{id}"

    def enrich_right(id: int) -> str:
        right_calls.append(id)
        return f"r_{id}"

    left_ids = [1, 2] if mode == "1:1" else [1, 1, 2]
    left = dc.read_values(id=left_ids, session=test_session).map(
        lval=enrich_left, output=str
    )
    right = dc.read_values(id=right_ids, session=test_session).map(
        rval=enrich_right, output=str
    )

    merged = left.merge(right, on="id", inner=True, validate=mode)
    assert left_calls == []
    assert right_calls == []

    if should_fail:
        with pytest.raises(DatasetMergeError, match="right"):
            merged.save("test_merge_validate_udf_fail")
        assert merged._query.temp_table_names == []
    else:
        saved = merged.save(f"test_merge_validate_udf_{mode.replace(':', '_')}")
        assert len(saved.to_list()) == len(left_ids)

    assert sorted(left_calls) == sorted(left_ids)
    assert sorted(right_calls) == sorted(right_ids)


def test_merge_validate_null_keys_and_default_values(test_session):
    l_single = dc.read_values(k=[None, None, "a"], lval=[1, 2, 3], session=test_session)
    r_single = dc.read_values(
        k=[None, None, "a"], rval=[10, 20, 30], session=test_session
    )
    assert l_single.merge(r_single, on="k", inner=True, validate="1:1").to_list() == [
        ("a", 3, "a", 30)
    ]

    l_comp = dc.read_values(
        k1=["a", "a", None], k2=["x", None, "y"], lval=[1, 2, 3], session=test_session
    )
    r_comp = dc.read_values(
        k1=["a", "a", "a", None, None, None],
        k2=["x", None, None, "y", "y", None],
        rval=[10, 20, 21, 30, 31, 40],
        session=test_session,
    )
    assert l_comp.merge(
        r_comp, on=["k1", "k2"], inner=True, validate="m:1"
    ).to_list() == [("a", "x", 1, "a", "x", 10)]

    # sa.null() compiles to SQL '=', never 'IS NULL', so NULL rows never match.
    assert (
        l_single.merge(
            r_single, on="k", right_on=sa.null(), inner=True, validate="m:1"
        ).to_list()
        == []
    )
    assert (
        l_single.merge(
            r_single, on=sa.null(), right_on="k", inner=True, validate="m:1"
        ).to_list()
        == []
    )

    with pytest.raises(DatasetMergeError, match="right"):
        dc.read_values(k=["", "a"], session=test_session).merge(
            dc.read_values(k=["", ""], session=test_session), on="k", validate="m:1"
        ).to_list()
    with pytest.raises(DatasetMergeError, match="right"):
        dc.read_values(k=[0, 1], session=test_session).merge(
            dc.read_values(k=[0, 0], session=test_session), on="k", validate="m:1"
        ).to_list()
    with pytest.raises(DatasetMergeError, match="right"):
        dc.read_values(k1=["a"], k2=[""], session=test_session).merge(
            dc.read_values(k1=["a", "a"], k2=["", ""], session=test_session),
            on=["k1", "k2"],
            validate="m:1",
        ).to_list()


def test_merge_validate_nested_cleanup_and_repeated_execution(test_session):
    a = dc.read_values(k=[1, 2], av=["a1", "a2"], session=test_session)
    b = dc.read_values(k=[1, 2], bv=["b1", "b2"], session=test_session)
    c_dup = dc.read_values(k=[1, 1], cv=["c1", "c2"], session=test_session)

    warehouse = test_session.catalog.warehouse
    before_tmp = set(warehouse.get_temp_table_names())
    nested_bad = a.merge(b.merge(c_dup, on="k", validate="m:1"), on="k", validate="m:1")
    with pytest.raises(DatasetMergeError, match="right"):
        nested_bad.to_list()
    assert set(warehouse.get_temp_table_names()) == before_tmp
    assert nested_bad._query.temp_table_names == []

    c_ok = dc.read_values(k=[1, 2], cv=["c1", "c2"], session=test_session)
    inner_merge = b.merge(c_ok, on="k", validate="1:1")
    outer_merge = a.merge(inner_merge, on="k", validate="1:1")
    for _ in range(3):
        assert len(outer_merge.to_list()) == 2
        assert outer_merge._query.temp_table_names == []
        assert inner_merge._query.temp_table_names == []


def test_merge_validate_preserves_sys_id_key_after_filter(test_session):
    dc.read_values(v=["a", "b", "c"], session=test_session).save(
        "test_merge_validate_sys_id_base"
    )
    left = dc.read_dataset(
        "test_merge_validate_sys_id_base", session=test_session
    ).filter(dc.C("v") != "a")
    right = dc.read_dataset("test_merge_validate_sys_id_base", session=test_session)

    expected = left.merge(right, on="sys.id", inner=True).order_by("v").to_list()
    actual = (
        left.merge(right, on="sys.id", inner=True, validate="1:1")
        .order_by("v")
        .to_list()
    )
    assert actual == expected == [("b", "b"), ("c", "c")]


def test_merge_validate_errors_self_join_empty_and_hash(test_session):
    left = dc.read_values(id=[1, 1], lval=["a", "b"], session=test_session)
    right = dc.read_values(id=[1, 1], rval=["x", "y"], session=test_session)

    assert (
        left.merge(right, on="id")._query.hash()
        == left.merge(right, on="id", validate=None)._query.hash()
    )
    assert len(left.merge(right, on="id", validate=None).to_list()) == 4

    h_none = left.merge(right, on="id")._query.hash()
    h_m1 = left.merge(right, on="id", validate="m:1")._query.hash()
    h_many_to_one = left.merge(right, on="id", validate="many_to_one")._query.hash()
    h_11 = left.merge(right, on="id", validate="1:1")._query.hash()
    assert h_m1 == h_many_to_one
    assert h_m1 != h_none
    assert h_m1 != h_11

    for bad in ("many_to_many", "m:m", "invalid", "", 123):
        with pytest.raises(ValueError, match="Invalid validate argument"):
            left.merge(right, on="id", validate=bad)  # type: ignore[arg-type]

    with pytest.raises(DatasetMergeError, match="id in right"):
        left.merge(
            dc.read_values(other=[1, 2], session=test_session), on="id", validate="m:1"
        )

    unique = dc.read_values(id=[1, 2], val=["a", "b"], session=test_session)
    assert len(unique.merge(unique, on="id", validate="1:1").to_list()) == 2
    with pytest.raises(DatasetMergeError, match="left"):
        left.merge(left, on="id", validate="1:1").to_list()

    empty = dc.read_values(
        id=[], val=[], output={"id": int, "val": str}, session=test_session
    )
    assert unique.merge(empty, on="id", inner=True, validate="1:1").to_list() == []
    assert empty.merge(unique, on="id", inner=True, validate="1:1").to_list() == []


def test_merge_func_key_with_implicit_right_on_consistent_across_validate(
    test_session,
):
    a = dc.read_values(
        name=["dir/a.txt", "dir/b.txt", "dir/c.txt"],
        lval=[1, 2, 3],
        session=test_session,
    )
    b = dc.read_values(
        name=["other/a.json", "other/b.json", "other/c.json"],
        rval=[10, 20, 30],
        session=test_session,
    )

    expected = [
        ("dir/a.txt", 1, "other/a.json", 10),
        ("dir/b.txt", 2, "other/b.json", 20),
        ("dir/c.txt", 3, "other/c.json", 30),
    ]
    self_expected = [
        ("dir/a.txt", 1, "dir/a.txt", 1),
        ("dir/b.txt", 2, "dir/b.txt", 2),
        ("dir/c.txt", 3, "dir/c.txt", 3),
    ]
    key = func.path.file_stem(dc.C("name"))
    for validate in (None, "1:1"):
        assert (
            a.merge(b, on=key, inner=True, validate=validate).order_by("name").to_list()
            == expected
        )
        assert (
            a.merge(a, on=key, inner=True, validate=validate).order_by("name").to_list()
            == self_expected
        )
