import hashlib
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fsspec.callbacks import Callback
from pydantic import Field, ValidationError

import datachain as dc
from datachain import File, FileError, ModelStore, TreeFile
from datachain.lib.file import CONTENT_DIGEST_CHUNK_SIZE, validate_relpaths
from datachain.lib.model_store import BUILTIN_MODELS
from tests.utils import e2e_subprocess_env

DIGEST_A = f"sha256:{'a' * 64}"
DIGEST_B = f"sha256:{'b' * 64}"
DIGEST_C = f"sha256:{'c' * 64}"


def _sha256(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _write(root: Path, rel: str, content: bytes, mode: int = 0o644) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if os.name != "nt":
        os.chmod(path, mode)
    return path


def _tf(src: Path, path: str, relpath: str, **kw) -> TreeFile:
    return TreeFile(source=src.as_uri(), path=path, relpath=relpath, **kw)


class _FakeCloudClient:
    def __init__(self, prefix: str, uploaded: list):
        self.PREFIX = prefix
        self.fs = type("FS", (), {"makedirs": staticmethod(lambda *a, **k: None)})()
        self._uploaded = uploaded

    def upload(self, data, rel_path, write_config=None):
        self._uploaded.append(data.read() if hasattr(data, "read") else data)
        return File(source=f"{self.PREFIX}bkt", path=rel_path)


class TestTreeFileModelAndPersistence:
    def test_exports_builtin_and_hidden_fields(self):
        assert dc.TreeFile is TreeFile
        assert issubclass(TreeFile, File)
        assert BUILTIN_MODELS["TreeFile"] == "datachain.lib.file"
        assert ModelStore.get("TreeFile") is TreeFile
        assert "mode" in TreeFile._hidden_fields
        assert "digest" not in TreeFile._hidden_fields
        assert "relpath" not in TreeFile._hidden_fields

    @pytest.mark.parametrize(
        "bad",
        ["", "abc", "sha256:0000", f"sha256:{'A' * 64}", f"sha256:{'g' * 64}"],
    )
    def test_digest_format_validation(self, bad):
        with pytest.raises(ValidationError, match="sha256:"):
            TreeFile(path="a.txt", relpath="a.txt", digest=bad)

    def test_as_tree_file_and_chain_roundtrip(self, test_session, tmp_path):
        src = tmp_path / "src"
        data = b"#!/bin/sh\necho hi\n"
        _write(src, "nested/run.sh", data)
        digest = _sha256(data)

        f = File.at(src / "nested/run.sh", session=test_session)
        tf = f.as_tree_file("bin/run.sh", mode=0o755, digest=digest)
        assert (tf.relpath, tf.mode, tf.digest, tf.read_bytes()) == (
            "bin/run.sh",
            0o755,
            digest,
            data,
        )

        def to_tree(file: File) -> TreeFile:
            return file.as_tree_file(
                "bin/run.sh", mode=0o755, digest=file.content_digest()
            )

        dc.read_storage(src.as_uri(), session=test_session).map(tree=to_tree).save(
            "tree_as_helper"
        )
        (loaded,) = dc.read_dataset("tree_as_helper", session=test_session).to_values(
            "tree"
        )
        assert isinstance(loaded, TreeFile)
        assert (loaded.relpath, loaded.mode, loaded.digest) == (
            "bin/run.sh",
            0o755,
            digest,
        )

    def test_fresh_process_reload_and_export(self, tmp_path, catalog_tmpfile):
        src, sub_out = tmp_path / "src", tmp_path / "out"
        content = b"hello tree\n"
        _write(src, "a/hello.txt", content)
        digest = _sha256(content)

        with dc.Session("saveTree", catalog=catalog_tmpfile) as session:
            tf = TreeFile(
                source=src.as_uri(),
                path="a/hello.txt",
                size=len(content),
                relpath="dir/hello.txt",
                mode=0o755,
                digest=digest,
            )
            dc.read_values(file=[tf], session=session).save("tree_fresh_ds")

        env = e2e_subprocess_env(catalog_tmpfile)
        src_root = str(Path(__file__).resolve().parents[2] / "src")
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [src_root, env.get("PYTHONPATH")])
        )

        reload_code = (
            "import os, stat; from pathlib import Path; import datachain as dc\n"
            "with dc.Session('reloadTree'):\n"
            "    chain = dc.read_dataset('tree_fresh_ds')\n"
            "    (loaded,) = chain.to_values('file')\n"
            "    assert type(loaded).__name__ == 'TreeFile'\n"
            "    assert loaded.relpath == 'dir/hello.txt'\n"
            f"    assert loaded.mode == 0o755 and loaded.digest == {digest!r}\n"
            f"    out = Path({str(sub_out)!r})\n"
            "    chain.to_storage(out)\n"
            "    p = out / 'dir/hello.txt'\n"
            f"    assert p.read_bytes() == {content!r}\n"
            "    if os.name != 'nt':\n"
            "        assert stat.S_IMODE(p.stat().st_mode) == 0o755\n"
        )
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", reload_code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_parquet_roundtrip_preserves_relpath_and_digest(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        content = b"parquet payload"
        _write(src, "raw/data.bin", content)
        digest = _sha256(content)

        pq_path = tmp_path / "tree.parquet"
        dc.read_values(
            file=[
                _tf(
                    src,
                    "raw/data.bin",
                    "pkg/data.bin",
                    size=len(content),
                    mode=0o755,
                    digest=digest,
                )
            ],
            session=test_session,
        ).to_parquet(pq_path)

        (loaded,) = dc.read_parquet(
            pq_path.as_uri(), source=False, session=test_session
        ).to_values("file")
        assert isinstance(loaded, TreeFile)
        assert (loaded.relpath, loaded.digest, loaded.path, loaded.size) == (
            "pkg/data.bin",
            digest,
            "raw/data.bin",
            len(content),
        )


class TestTreeFileResolveAndDigest:
    @pytest.mark.parametrize(
        "scenario",
        [
            "unchanged",
            "etag_changed",
            "version_changed",
            "missing_unresolved",
            "missing_deleted",
        ],
    )
    def test_resolve_tree_file(self, test_session, tmp_path, scenario):
        from datachain.client.local import FileClient

        src = tmp_path / "src"
        p = _write(src, "f.txt", b"v1")
        digest = _sha256(b"v1")
        cb = Callback()

        if scenario.startswith("missing_"):
            tf = _tf(
                src,
                "missing.txt",
                "sub/missing.txt",
                etag="" if scenario == "missing_unresolved" else "old-etag",
                mode=0o755,
                digest=DIGEST_A,
            )
            tf._set_stream(test_session.catalog, caching_enabled=True, download_cb=cb)
            res = tf.resolve()
            expected_digest = DIGEST_A if scenario == "missing_unresolved" else None
        else:
            initial = File.at(p, session=test_session).resolve()
            tf = initial.as_tree_file("bin/f.txt", mode=0o755, digest=digest)
            tf._set_stream(test_session.catalog, caching_enabled=True, download_cb=cb)
            if scenario == "etag_changed":
                mtime = p.stat().st_mtime + 2
                p.write_bytes(b"v2-updated")
                os.utime(p, (mtime, mtime))
                res = tf.resolve()
                expected_digest = None
            elif scenario == "version_changed":
                tf.version = "v1"
                info = File(
                    source=src.as_uri(),
                    path="f.txt",
                    size=2,
                    etag=tf.etag,
                    version="v2",
                )
                with patch.object(FileClient, "get_file_info", return_value=info):
                    res = tf.resolve()
                expected_digest = None
            else:
                res = tf.resolve()
                expected_digest = digest

        assert isinstance(res, TreeFile)
        assert (res.relpath, res.mode, res.digest) == (
            tf.relpath,
            0o755,
            expected_digest,
        )
        assert res._caching_enabled is True
        assert res._download_cb is cb

    def test_resolve_preserves_aliased_subclass(self, test_session, tmp_path):
        class AliasedFile(File):
            my_field: str = Field(alias="myAlias")

        src = tmp_path / "src"
        _write(src, "doc.txt", b"hi")
        for name, expected_size in [("doc.txt", 2), ("nope.txt", 0)]:
            af = AliasedFile(source=src.as_uri(), path=name, myAlias="keep")
            af._set_stream(test_session.catalog)
            res = af.resolve()
            assert isinstance(res, AliasedFile)
            assert (res.my_field, res.size) == ("keep", expected_size)

    def test_content_digest_streaming_and_pinning(self, test_session, tmp_path):
        src = tmp_path / "src"
        payload = b"0123456789abcdef" * (CONTENT_DIGEST_CHUNK_SIZE // 16 + 17)
        p = _write(src, "large.bin", payload)
        expected = _sha256(payload)

        f = File.at(p, session=test_session)
        assert f.content_digest() == expected
        assert f.content_digest() != f.get_hash()
        assert File.at(
            _write(src, "empty.bin", b""), session=test_session
        ).content_digest() == _sha256(b"")

        # Local/Azure (PINNED_VERSION_IS_IMMUTABLE=False) re-hash; S3/GCS reuse digest
        tf_local = f.as_tree_file("large.bin", digest=DIGEST_B)
        tf_local.version = "v1"
        assert tf_local.content_digest() == expected

        for source in ("s3://bkt", "gs://bkt"):
            tf_pinned = TreeFile(
                source=source,
                path="pinned.bin",
                version="v42",
                relpath="pinned.bin",
                digest=DIGEST_C,
            )
            tf_pinned._set_stream(test_session.catalog)
            assert tf_pinned.content_digest() == DIGEST_C

        tf_az = TreeFile(
            source="az://container",
            path="blob.bin",
            version="v42",
            relpath="blob.bin",
            digest=DIGEST_C,
        )
        tf_az._set_stream(test_session.catalog)
        with patch.object(File, "content_digest", return_value=DIGEST_A) as mock:
            assert tf_az.content_digest() == DIGEST_A
            mock.assert_called_once()

    def test_open_write_invalidates_digest_immediately(self, test_session, tmp_path):
        src = tmp_path / "src"
        p = _write(src, "m.txt", b"initial")
        tf = File.at(p, session=test_session).as_tree_file(
            "m.txt", digest=_sha256(b"initial")
        )
        with pytest.raises(RuntimeError, match="boom"):
            with tf.open("wb") as fh:
                assert tf.digest is None
                fh.write(b"partial")
                raise RuntimeError("boom")
        assert tf.digest is None
        assert tf.content_digest() == _sha256(b"partial")


class TestTreeFileExportAndPlacement:
    @pytest.mark.parametrize(
        "placement,expected",
        [
            (None, ["docs/a.txt", "bin/b.sh"]),
            ("relpath", ["docs/a.txt", "bin/b.sh"]),
            ("filename", ["a.txt", "b.sh"]),
            ("fullpath", ["deep/a.txt", "deep/b.sh"]),
        ],
    )
    def test_to_storage_placements(self, test_session, tmp_path, placement, expected):
        src = tmp_path / "src"
        _write(src, "deep/a.txt", b"alpha")
        _write(src, "deep/b.sh", b"beta")
        files = [
            _tf(src, "deep/a.txt", "docs/a.txt", digest=_sha256(b"alpha")),
            _tf(src, "deep/b.sh", "bin/b.sh", digest=_sha256(b"beta")),
        ]
        out = tmp_path / "out"
        dc.read_values(file=files, session=test_session).to_storage(
            out, placement=placement
        )
        assert (out / expected[0]).read_bytes() == b"alpha"
        assert (out / expected[1]).read_bytes() == b"beta"

    def test_relpath_rejected_on_base_file_and_optional_and_mixed_union(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        _write(src, "same.txt", b"base")
        _write(src, "other.txt", b"tree")

        chain = dc.read_storage(src.as_uri(), session=test_session)
        with pytest.raises(ValueError, match="requires TreeFile"):
            chain.to_storage(tmp_path / "fail", placement="relpath")

        out_opt = tmp_path / "out_opt"
        dc.read_values(
            file=[_tf(src, "other.txt", "sub/other.txt"), None],
            output={"file": TreeFile | None},
            session=test_session,
        ).to_storage(out_opt)
        assert (out_opt / "sub/other.txt").read_bytes() == b"tree"

        out_mix = tmp_path / "out_mix"
        with pytest.raises(ValueError, match="relpath collision"):
            dc.read_values(
                file=[
                    File(source=src.as_uri(), path="same.txt"),
                    _tf(src, "other.txt", "same.txt"),
                ],
                output={"file": File | TreeFile},
                session=test_session,
            ).to_storage(out_mix)
        assert not out_mix.exists()

    def test_export_digest_mismatch_leaves_no_output(self, test_session, tmp_path):
        src = tmp_path / "src"
        p = _write(src, "data.txt", b"original")
        chain = dc.read_values(
            file=[_tf(src, "data.txt", "data.txt", digest=_sha256(b"original"))],
            session=test_session,
        ).persist()
        p.write_bytes(b"tampered")

        out = tmp_path / "out"
        with pytest.raises(FileError, match="Digest mismatch"):
            chain.to_storage(out)
        assert not (out / "data.txt").exists()
        assert not out.exists() or list(out.iterdir()) == []

    def test_cloud_export_verifies_digest_and_skips_symlink(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        _write(src, "p.bin", b"cloud")
        for prefix in ("s3://", "gs://", "az://"):
            uploaded: list[bytes] = []
            fake = _FakeCloudClient(prefix, uploaded)
            dst = f"{prefix}bkt/out"

            tf = _tf(src, "p.bin", "pkg/p.bin", digest=_sha256(b"cloud"))
            tf._set_stream(test_session.catalog)
            with patch.object(
                File, "_resolve_destination", return_value=(fake, "out/pkg/p.bin")
            ):
                tf.export(dst, link_type="symlink")
            assert uploaded == [b"cloud"]

            uploaded.clear()
            tf_bad = _tf(src, "p.bin", "pkg/p.bin", digest=DIGEST_A)
            tf_bad._set_stream(test_session.catalog)
            with (
                patch.object(
                    File, "_resolve_destination", return_value=(fake, "out/pkg/p.bin")
                ),
                pytest.raises(FileError, match="Digest mismatch"),
            ):
                tf_bad.export(dst)
            assert uploaded == []

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode/symlink semantics")
    def test_posix_modes_readonly_overwrite_and_mode_none_preservation(
        self, test_session, tmp_path
    ):
        src, out = tmp_path / "src", tmp_path / "out"
        for name in ("exec.sh", "plain.txt", "ro.txt", "suid.sh", "secret.txt"):
            _write(src, name, name.encode(), mode=0o644)

        out.mkdir()
        (out / "secret.txt").write_bytes(b"old")
        os.chmod(out / "secret.txt", 0o600)

        files = [
            _tf(src, "exec.sh", "exec.sh", mode=0o755),
            _tf(src, "plain.txt", "plain.txt", mode=0o644),
            _tf(src, "ro.txt", "ro.txt", mode=0o444),
            _tf(src, "suid.sh", "suid.sh", mode=0o4755),
            _tf(src, "secret.txt", "secret.txt", mode=None),
        ]
        dc.read_values(file=files, session=test_session).to_storage(out)

        assert stat.S_IMODE((out / "exec.sh").stat().st_mode) == 0o755
        assert stat.S_IMODE((out / "plain.txt").stat().st_mode) == 0o644
        assert stat.S_IMODE((out / "ro.txt").stat().st_mode) == 0o444
        assert stat.S_IMODE((out / "suid.sh").stat().st_mode) == 0o755
        assert stat.S_IMODE((out / "secret.txt").stat().st_mode) == 0o600

        _write(src, "ro.txt", b"ro-v2")
        dc.read_values(
            file=[_tf(src, "ro.txt", "ro.txt", mode=0o444)], session=test_session
        ).to_storage(out)
        assert (out / "ro.txt").read_bytes() == b"ro-v2"
        assert stat.S_IMODE((out / "ro.txt").stat().st_mode) == 0o444

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks/chmod test")
    def test_symlink_and_copy_export_reexport_behavior(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        payload = b"#!/bin/sh\necho ok\n"
        src_file = _write(src, "run.sh", payload, mode=0o644)
        digest = _sha256(payload)

        chain = dc.read_values(
            file=[_tf(src, "run.sh", "bin/run.sh", mode=0o755, digest=digest)],
            session=test_session,
        ).settings(cache=False)
        dst = out / "bin/run.sh"
        chain.to_storage(out, link_type="symlink")
        chain.to_storage(out, link_type="symlink")
        assert dst.is_symlink()
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        chain.to_storage(out, link_type="copy")
        assert not dst.is_symlink()
        assert dst.read_bytes() == payload
        assert stat.S_IMODE(dst.stat().st_mode) == 0o755
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        dc.read_values(
            file=[_tf(src, "run.sh", "run.sh", mode=0o755, digest=digest)],
            session=test_session,
        ).settings(cache=False).to_storage(src, link_type="symlink")
        assert stat.S_IMODE(src_file.stat().st_mode) == 0o644

        with pytest.raises(FileError, match="Digest mismatch"):
            dc.read_values(
                file=[_tf(src, "run.sh", "bin/bad.sh", mode=0o755, digest=DIGEST_A)],
                session=test_session,
            ).settings(cache=False).to_storage(out, link_type="symlink")
        assert not (out / "bin/bad.sh").is_symlink()

        out2 = tmp_path / "out2"
        f = File.at(src / "run.sh", session=test_session)
        f.export(out2, placement="filename", use_cache=True, link_type="symlink")
        dst2 = out2 / "run.sh"
        assert dst2.is_symlink()
        f.export(out2, placement="filename", use_cache=True, link_type="copy")
        assert not dst2.is_symlink()
        assert dst2.read_bytes() == payload


class TestTreeFilePreflightAndSymlinkSafety:
    @pytest.mark.parametrize(
        "relpaths,match",
        [
            ([""], "must not be empty"),
            (["/abs/path.txt"], "must not be absolute"),
            (["dir/"], "must not be a directory"),
            (["../escape.txt"], "must not contain"),
            (["a/../b.txt"], "must not contain"),
            (["."], "must not contain"),
            (["a//b.txt"], "empty segments"),
            (["bad\x00name.txt"], "NUL"),
            (["a/b.txt", "a/b.txt"], "relpath collision"),
            (["\u00e9clair.txt", "e\u0301clair.txt"], "relpath collision"),
            (["a", "a/b"], "file-vs-directory"),
            (["a/b", "a"], "file-vs-directory"),
        ],
    )
    def test_validate_relpaths_rejections(self, relpaths, match):
        with pytest.raises(ValueError, match=match):
            validate_relpaths(relpaths)

    @pytest.mark.parametrize(
        "relpaths,match",
        [
            (["README.md", "readme.md"], "relpath collision"),
            (["include/xt_DSCP.h", "include/xt_dscp.h"], "relpath collision"),
            (["Dir", "dir/file.txt"], "file-vs-directory"),
        ],
    )
    def test_validate_relpaths_case_insensitive_rejections(
        self, tmp_path, relpaths, match
    ):
        with pytest.raises(ValueError, match=match):
            validate_relpaths(relpaths, case_insensitive=True)
        with patch("datachain.lib.file._is_case_insensitive_dir", return_value=True):
            with pytest.raises(ValueError, match=match):
                validate_relpaths(relpaths, output=tmp_path)

    def test_validate_relpaths_allows_distinct_case_on_cloud_and_case_sensitive_fs(
        self, test_session, tmp_path
    ):
        pairs = ["include/xt_DSCP.h", "include/xt_dscp.h"]
        validate_relpaths(pairs)
        for prefix in ("s3://", "gs://", "az://"):
            validate_relpaths(pairs, output=f"{prefix}bucket/out")
        with patch("datachain.lib.file._is_case_insensitive_dir", return_value=False):
            validate_relpaths(pairs, output=tmp_path)

        # End-to-end cloud export allows case-distinct relpaths even from macOS.
        src = tmp_path / "src"
        _write(src, "upper.h", b"#define DSCP 1\n")
        _write(src, "lower.h", b"#define dscp 2\n")
        files = [
            _tf(src, "upper.h", "include/xt_DSCP.h"),
            _tf(src, "lower.h", "include/xt_dscp.h"),
        ]

        class _PathCaptureClient(_FakeCloudClient):
            def upload(self, data, rel_path, write_config=None):
                self._uploaded.append(rel_path)
                return File(source=f"{self.PREFIX}bkt", path=rel_path)

        for prefix in ("s3://", "gs://", "az://"):
            uploaded: list[str] = []
            fake = _PathCaptureClient(prefix, uploaded)
            with patch.object(
                File,
                "_resolve_destination",
                side_effect=lambda dst, *a, _f=fake, **kw: (_f, dst),
            ):
                dc.read_values(file=files, session=test_session).to_storage(
                    f"{prefix}bkt/linux"
                )
            assert sorted(uploaded) == [
                f"{prefix}bkt/linux/include/xt_DSCP.h",
                f"{prefix}bkt/linux/include/xt_dscp.h",
            ]

    def test_preflight_failure_writes_zero_files(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        _write(src, "ok.txt", b"ok")
        _write(src, "bad.txt", b"bad")
        with pytest.raises(ValueError, match="must not contain"):
            dc.read_values(
                file=[_tf(src, "ok.txt", "ok.txt"), _tf(src, "bad.txt", "../bad.txt")],
                session=test_session,
            ).to_storage(out)
        assert not (out / "ok.txt").exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_parent_symlink_rejected_and_leaf_symlink_replaced_safely(
        self, test_session, tmp_path
    ):
        src, out, outside = tmp_path / "src", tmp_path / "out", tmp_path / "outside"
        out.mkdir()
        outside.mkdir()
        _write(src, "sub/pwn.txt", b"evil")
        (out / "sub").symlink_to(outside)

        tf = _tf(src, "sub/pwn.txt", "sub/pwn.txt")
        with pytest.raises(ValueError, match="symlink escape"):
            dc.read_values(file=[tf], session=test_session).to_storage(out)
        tf._set_stream(test_session.catalog)
        for placement in (None, "relpath"):
            with pytest.raises(FileError, match="symlink escape"):
                tf.export(out, placement=placement)
        assert not (outside / "pwn.txt").exists()

        # Explicit non-relpath placements allow user-created symlink subdirectories.
        tf.export(out, placement="filepath")
        assert (outside / "pwn.txt").read_bytes() == b"evil"
        (outside / "pwn.txt").unlink()
        base_f = File(source=src.as_uri(), path="sub/pwn.txt")
        base_f._set_stream(test_session.catalog)
        base_f.export(out, placement="filepath")
        assert (outside / "pwn.txt").read_bytes() == b"evil"

        outside_file = outside / "precious.txt"
        outside_file.write_bytes(b"precious")
        os.chmod(outside_file, 0o600)
        (out / "a.txt").symlink_to(outside_file)
        _write(src, "a.txt", b"new-content")
        dc.read_values(
            file=[_tf(src, "a.txt", "a.txt", mode=0o755)], session=test_session
        ).to_storage(out)
        assert not (out / "a.txt").is_symlink()
        assert (out / "a.txt").read_bytes() == b"new-content"
        assert stat.S_IMODE((out / "a.txt").stat().st_mode) == 0o755
        assert outside_file.read_bytes() == b"precious"
        assert stat.S_IMODE(outside_file.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_internal_symlink_aliased_parent_dirs_rejected(
        self, test_session, tmp_path
    ):
        src, out = tmp_path / "src", tmp_path / "out"
        (out / "real").mkdir(parents=True)
        (out / "alias").symlink_to(out / "real")
        (out / "self_alias").symlink_to(out)

        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(["real/a.txt", "alias/a.txt"], output=out)

        with pytest.raises(ValueError, match="relpath collision"):
            validate_relpaths(["a.txt", "self_alias/a.txt"], output=out)

        with pytest.raises(ValueError, match="file-vs-directory"):
            validate_relpaths(["real/sub/a.txt", "alias/sub"], output=out)

        _write(src, "x.txt", b"one")
        _write(src, "y.txt", b"two")
        with pytest.raises(ValueError, match="relpath collision"):
            dc.read_values(
                file=[
                    _tf(src, "x.txt", "real/same.txt"),
                    _tf(src, "y.txt", "alias/same.txt"),
                ],
                session=test_session,
            ).to_storage(out)
        assert not (out / "real" / "same.txt").exists()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlinks test")
    def test_mixed_file_tree_file_and_file_save_replace_leaf_symlink_safely(
        self, test_session, tmp_path
    ):
        src, out, outside = tmp_path / "src", tmp_path / "out", tmp_path / "outside"
        out.mkdir()
        outside.mkdir()

        outside_plain = outside / "precious_plain.txt"
        outside_plain.write_bytes(b"keep-plain")
        os.chmod(outside_plain, 0o600)

        outside_tree = outside / "precious_tree.txt"
        outside_tree.write_bytes(b"keep-tree")
        os.chmod(outside_tree, 0o600)

        _write(src, "plain.txt", b"new-plain")
        _write(src, "tree.txt", b"new-tree")

        plain_dst = out / "plain.txt"
        tree_dst = out / "tree.txt"
        plain_dst.symlink_to(outside_plain)
        tree_dst.symlink_to(outside_tree)

        dc.read_values(
            file=[
                File(source=src.as_uri(), path="plain.txt"),
                _tf(src, "tree.txt", "tree.txt"),
            ],
            output={"file": File | TreeFile},
            session=test_session,
        ).to_storage(out)

        assert not plain_dst.is_symlink()
        assert plain_dst.read_bytes() == b"new-plain"
        assert outside_plain.read_bytes() == b"keep-plain"
        assert stat.S_IMODE(outside_plain.stat().st_mode) == 0o600

        assert not tree_dst.is_symlink()
        assert tree_dst.read_bytes() == b"new-tree"
        assert outside_tree.read_bytes() == b"keep-tree"
        assert stat.S_IMODE(outside_tree.stat().st_mode) == 0o600

        save_dst = out / "direct.txt"
        save_dst.symlink_to(outside_plain)
        f = File.at(src / "plain.txt", session=test_session)
        saved = f.save(str(save_dst))
        assert not save_dst.is_symlink()
        assert save_dst.read_bytes() == b"new-plain"
        assert saved.read_bytes() == b"new-plain"
        assert outside_plain.read_bytes() == b"keep-plain"

    def test_resolve_destination_merges_client_config_overrides(
        self, test_session, tmp_path
    ):
        src = tmp_path / "src"
        _write(src, "a.txt", b"payload")
        f = File.at(src / "a.txt", session=test_session)

        catalog = test_session.catalog
        catalog.source_client_configs["s3://bkt"] = {
            "endpoint_url": "http://127.0.0.1:9000",
            "anon": True,
        }

        captured: list[tuple[str, dict | None]] = []

        def fake_get_client(uri: str, *, client_config: dict | None = None, **config):
            captured.append(
                (str(uri), client_config if client_config is not None else config)
            )
            return object()

        with patch.object(catalog, "get_client", side_effect=fake_get_client):
            _, rel_path = f._resolve_destination(
                "s3://bkt/out/a.txt", client_config={"anon": False}
            )
            _, rel_path_default = f._resolve_destination("s3://bkt/out/b.txt")

        assert rel_path == "out/a.txt"
        assert rel_path_default == "out/b.txt"
        assert captured == [
            (
                "s3://bkt",
                {"endpoint_url": "http://127.0.0.1:9000", "anon": False},
            ),
            (
                "s3://bkt",
                {"endpoint_url": "http://127.0.0.1:9000", "anon": True},
            ),
        ]

    @pytest.mark.skipif(os.name == "nt", reason="POSIX NAME_MAX=255 / fchmod test")
    def test_atomic_write_long_basename_near_name_max(self, test_session, tmp_path):
        src, out = tmp_path / "src", tmp_path / "out"
        long_name = "x" * 240 + ".txt"
        payload = b"long filename payload"
        _write(src, long_name, payload)

        tf = _tf(src, long_name, long_name, mode=0o755, digest=_sha256(payload))
        dc.read_values(file=[tf], session=test_session).to_storage(out)
        dst = out / long_name
        assert dst.read_bytes() == payload
        assert stat.S_IMODE(dst.stat().st_mode) == 0o755
        assert [p.name for p in out.iterdir()] == [long_name]

        save_dst = tmp_path / ("s" * 240 + ".txt")
        saved = File.at(src / long_name, session=test_session).save(str(save_dst))
        assert saved.read_bytes() == payload
        assert stat.S_IMODE(save_dst.stat().st_mode) != 0

    def test_win_verbatim_prefix_and_parent_check(self, monkeypatch, tmp_path):
        from datachain.fs.utils import _strip_win_verbatim
        from datachain.lib.file import _check_parent_within_output

        with monkeypatch.context() as mp:
            mp.setattr(os, "name", "nt")
            assert _strip_win_verbatim(r"\\?\C:\out\bin") == r"C:\out\bin"
            assert _strip_win_verbatim(r"\\?\UNC\srv\share\out") == r"\\srv\share\out"
            assert _strip_win_verbatim(r"C:\out\bin") == r"C:\out\bin"

        if os.name == "nt":
            out = tmp_path / "out"
            out_abs = os.path.abspath(out)
            dst = os.path.join(out_abs, "bin", "b.sh")

            def fake_realpath(p: str) -> str:
                if os.path.normcase(p) == os.path.normcase(os.path.dirname(dst)):
                    return "\\\\?\\" + p
                return p

            with patch("os.path.realpath", side_effect=fake_realpath):
                resolved = _check_parent_within_output(out_abs, dst)
                assert resolved == os.path.dirname(dst)
                validate_relpaths(["docs/a.txt", "bin/b.sh"], output=out)

            # Real symlink/junction escape with verbatim prefix is still rejected.
            outside = os.path.abspath(tmp_path / "outside")
            with (
                patch(
                    "os.path.realpath",
                    side_effect=lambda p: (
                        "\\\\?\\" + outside
                        if os.path.normcase(p) == os.path.normcase(os.path.dirname(dst))
                        else p
                    ),
                ),
                pytest.raises(ValueError, match="symlink escape"),
            ):
                _check_parent_within_output(out_abs, dst)
