"""User-scenario tests for ``to_storage()`` over unions and optional files."""

import re

import pytest

import datachain as dc
from datachain import C, DataModel
from datachain.lib.file import (
    AudioFragment,
    File,
    ImageFile,
    VideoFile,
    VideoFragment,
)
from datachain.lib.utils import DataChainParamsError


class NamedError(DataModel):
    path: str


class NumberedError(DataModel):
    path: int


class MediaItem(DataModel):
    media: ImageFile | VideoFile


@pytest.mark.parametrize(
    ("signal", "msg"),
    [
        ("frag", "'frag' is not a file; did you mean signal='frag.video'?"),
        (
            "frags",
            (
                "'frags' is not a file; did you mean signal='frags.AudioFragment.audio'"
                " or signal='frags.VideoFragment.video'?"
            ),
        ),
        (
            "media_item",
            "'media_item' is not a file; did you mean signal='media_item.media'?",
        ),
        (
            "outer_media",
            (
                "'outer_media' is not a file; "
                "did you mean signal='outer_media.MediaItem.media'?"
            ),
        ),
        ("mixed", "'mixed' is not a file"),
    ],
)
def test_to_storage_rejects_a_signal_without_files(test_session, tmp_path, signal, msg):
    """Non-file signals suggest nested file subpaths when available or explain error."""
    file = VideoFile(source=tmp_path.as_uri(), path="v.mp4")
    fragment = VideoFragment(video=file, start=0, end=1)
    output = {
        "frag": VideoFragment,
        "frags": VideoFragment | AudioFragment,
        "media_item": MediaItem,
        "outer_media": MediaItem | int,
        "mixed": int | str,
    }
    values = [fragment, fragment, MediaItem(media=file), MediaItem(media=file), 1]
    chain = dc.read_values(
        **{k: [v] for k, v in zip(output, values, strict=True)},
        output=output,
        session=test_session,
    )
    with pytest.raises(DataChainParamsError, match=re.escape(msg) + "$"):
        chain.to_storage(tmp_path / "out", signal=signal)


@pytest.mark.parametrize(
    ("values", "exported"),
    [
        (["file", "a", None], ["content"]),
        (["a", None], []),
        ([], []),
        ([None], []),
    ],
    ids=["mixed_with_file", "non_file_only", "empty", "all_none"],
)
def test_to_storage_exports_files_and_skips_non_file_union_rows(
    test_session, tmp_path, values, exported
):
    """``File | str | None`` exports present files and no-ops when zero files match."""
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    resolved = [file if v == "file" else v for v in values]
    chain = dc.read_values(
        value=resolved, output={"value": File | str | None}, session=test_session
    )
    output = tmp_path / "out"
    chain.to_storage(output, signal="value")
    assert [p.read_text() for p in output.rglob("*.txt")] == exported


@pytest.mark.parametrize("other", [NamedError(path="a.txt"), NumberedError(path=1)])
def test_to_storage_reads_paths_only_from_the_file_types_of_a_union(
    test_session, tmp_path, other
):
    """Non-File models with a ``path`` field are skipped rather than read as files."""
    (tmp_path / "a.txt").write_text("content")
    file = File(source=tmp_path.as_uri(), path="a.txt")
    chain = dc.read_values(
        value=[file, other], output={"value": File | type(other)}, session=test_session
    )
    chain.to_storage(tmp_path / "out", signal="value", placement="filename")
    assert [p.read_text() for p in (tmp_path / "out").iterdir()] == ["content"]


@pytest.mark.parametrize(
    ("signal", "second", "exported"),
    [
        ("value", "b.bin", {"a.bin": b"image", "b.bin": b"video"}),
        ("value.ImageFile", "a.bin", {"a.bin": b"image"}),
    ],
    ids=["both_arms", "image_arm_only"],
)
def test_to_storage_exports_union_arms_with_filename_placement(
    test_session, tmp_path, signal, second, exported
):
    """Filename export writes all active union arms or a single selected arm."""
    for path, data in (("left/a.bin", b"image"), (f"right/{second}", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path=f"right/{second}"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    output = tmp_path / "out"
    chain.to_storage(output, signal=signal, placement="filename")
    assert {p.name: p.read_bytes() for p in output.iterdir()} == exported


def test_to_storage_union_duplicate_filename_raises(test_session, tmp_path):
    """Filename collisions across two arms of a file union raise ``ValueError``."""
    for path, data in (("left/a.bin", b"image"), ("right/a.bin", b"video")):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_bytes(data)
    chain = dc.read_values(
        value=[
            ImageFile(source=tmp_path.as_uri(), path="left/a.bin"),
            VideoFile(source=tmp_path.as_uri(), path="right/a.bin"),
        ],
        output={"value": ImageFile | VideoFile},
        session=test_session,
    )
    with pytest.raises(ValueError, match="Files with the same name found"):
        chain.to_storage(tmp_path / "out", signal="value", placement="filename")


def test_to_storage_file_union_with_no_file_rows_is_noop(test_session, tmp_path):
    """File-capable unions whose rows hold no active ``File`` arm no-op cleanly."""
    (tmp_path / "b.mp4").write_bytes(b"vid")
    vid = VideoFile(source=tmp_path.as_uri(), path="b.mp4")

    no_file_arm = dc.read_values(
        v=[VideoFragment(video=vid, start=0, end=1)],
        output={"v": ImageFile | VideoFragment},
        session=test_session,
    )
    out_mixed = tmp_path / "mixed_no_files"
    no_file_arm.to_storage(out_mixed, signal="v")
    assert not out_mixed.exists()

    class DocFile(File):
        thumbnail: ImageFile

    no_files = dc.read_values(v=[1], output={"v": DocFile | int}, session=test_session)
    out_doc = tmp_path / "doc_empty"
    no_files.to_storage(out_doc, signal="v")
    assert not out_doc.exists()


def test_to_storage_nested_union_exports_after_save(test_session, tmp_path):
    """Exporting nested unions and optionals works via ``save()`` and ``C(...)``."""
    (tmp_path / "a.bin").write_bytes(b"img")
    (tmp_path / "b.mp4").write_bytes(b"vid")
    img = ImageFile(source=tmp_path.as_uri(), path="a.bin")
    vid = VideoFile(source=tmp_path.as_uri(), path="b.mp4")

    dc.read_values(file=[img], session=test_session).to_storage(
        tmp_path / "col_ref", signal=C("file"), placement="filename"
    )
    assert [p.name for p in (tmp_path / "col_ref").iterdir()] == ["a.bin"]

    chain = dc.read_values(
        outer=[MediaItem(media=img), None, MediaItem(media=vid)],
        media=[img, None, vid],
        output={"outer": MediaItem | None, "media": ImageFile | VideoFile | None},
        session=test_session,
    )
    chain.save("saved_media_union")
    reloaded = dc.read_dataset("saved_media_union", session=test_session)

    reloaded.to_storage(tmp_path / "nested", signal="outer.media", placement="filename")
    assert {p.name: p.read_bytes() for p in (tmp_path / "nested").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    reloaded.to_storage(tmp_path / "nullable", signal="media", placement="filename")
    assert {p.name: p.read_bytes() for p in (tmp_path / "nullable").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    reloaded.to_storage(
        tmp_path / "nested_col", signal=C("outer.media"), placement="filename"
    )
    assert {p.name: p.read_bytes() for p in (tmp_path / "nested_col").iterdir()} == {
        "a.bin": b"img",
        "b.mp4": b"vid",
    }

    mixed = dc.read_values(
        v=[img, VideoFragment(video=vid, start=0, end=1)],
        frag=[VideoFragment(video=vid, start=0, end=1), None],
        output={"v": ImageFile | VideoFragment, "frag": VideoFragment | None},
        session=test_session,
    )
    mixed.to_storage(tmp_path / "omitted_arm", signal="v.video", placement="filename")
    assert [p.name for p in (tmp_path / "omitted_arm").iterdir()] == ["b.mp4"]
    mixed.to_storage(tmp_path / "opt_plain", signal="frag.video", placement="filename")
    assert [p.name for p in (tmp_path / "opt_plain").iterdir()] == ["b.mp4"]

    dc.read_values(
        media=[img], output={"media": ImageFile | VideoFile}, session=test_session
    ).to_storage(
        tmp_path / "absent_arm", signal="media.VideoFile", placement="filename"
    )
    assert not (tmp_path / "absent_arm").exists()


def test_to_storage_union_of_file_and_optional_file_exports_present_rows(
    test_session, tmp_path
):
    """Unioning a ``File`` chain with a ``File | None`` chain exports present files."""
    (tmp_path / "a.txt").write_text("hello")
    plain_file = dc.read_values(
        file=[File(source=tmp_path.as_uri(), path="a.txt")],
        output={"file": File},
        session=test_session,
    )
    none_file = dc.read_values(
        file=[None], output={"file": File | None}, session=test_session
    )
    out = tmp_path / "union_opt"
    plain_file.union(none_file).to_storage(out, placement="filename")
    assert {p.name: p.read_text() for p in out.iterdir()} == {"a.txt": "hello"}
