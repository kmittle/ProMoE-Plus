"""Tiny CPU evaluations and NAS cache tests. All reference data is synthetic."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from evaluation import reference_cache as cache, run_eval


HERE = Path(__file__).resolve().parent
HAS_TF = importlib.util.find_spec("tensorflow") is not None


def _features():
    pool = np.arange(24, dtype=np.float32).reshape(6, 4)
    spatial = pool[:, :3]
    return dict(pool_acts=pool, ref_radii=np.ones((6, 1), dtype=np.float32),
                mu=pool.mean(0), sigma=np.cov(pool, rowvar=False),
                mu_s=spatial.mean(0), sigma_s=np.cov(spatial, rowvar=False))


def _contender(path, meta, barrier, queue):
    # No worker can publish until every peer is computing, including fallbacks.
    def compute():
        barrier.wait(timeout=15)
        return _features()

    with mock.patch.object(cache.os, "replace", wraps=os.replace) as publish:
        result = cache.load_or_compute(path, meta, compute)
        queue.put((publish.call_count, result["pool_acts"].tolist()))


class ReferenceCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root / "reference.npz"
        np.savez(self.ref, arr_0=np.zeros((6, 4, 4, 3), np.uint8))
        self.path = self.root / "reference_eval_cache.npz"
        self.meta = cache.cache_metadata(
            self.ref, 6, (3,), pool_dim=4, spatial_dim=3, cache_path=self.path
        )
        self.lock = Path(str(self.path) + ".lock")
        env = mock.patch.dict(os.environ, PROMOE_REF_CACHE_LOCK_STALE_SEC="900")
        env.start()
        self.addCleanup(env.stop)

    def write_lock(self, **changes):
        record = dict(host=socket.gethostname(), pid=os.getpid(), created_at=time.time(), token="other")
        record.update(changes)
        self.lock.write_text(json.dumps(record))
        return record

    def test_contended_lock_and_permission_denied_never_wait_or_publish(self):
        for host in (socket.gethostname(), "other-host"):
            record = self.write_lock(host=host)
            compute = mock.Mock(side_effect=_features)
            result = cache.load_or_compute(self.path, self.meta, compute)
            np.testing.assert_array_equal(result["pool_acts"], _features()["pool_acts"])
            self.assertIsNone(cache.load_or_compute(self.path, self.meta, compute, prepare_only=True))
            compute.assert_called_once()
            self.assertEqual(json.loads(self.lock.read_text()), record)
            self.assertFalse(self.path.exists())
        self.lock.unlink()
        with mock.patch.object(cache.os, "open", side_effect=PermissionError("read-only")) as create:
            cache.load_or_compute(self.path, self.meta, _features)
            create.assert_called_once()
        self.assertFalse(self.path.exists())

    def test_simultaneous_miss_single_writer_and_lock_free_hit(self):
        ctx = multiprocessing.get_context("spawn")
        barrier, queue = ctx.Barrier(3), ctx.Queue()
        workers = [ctx.Process(target=_contender, args=(self.path, self.meta, barrier, queue)) for _ in range(3)]
        try:
            for worker in workers:
                worker.start()
            results = [queue.get(timeout=25) for _ in workers]
            self.assertEqual(sum(writes for writes, _ in results), 1)
            for _, pool in results:
                np.testing.assert_array_equal(pool, _features()["pool_acts"])
            for worker in workers:
                worker.join(timeout=10)
                self.assertEqual(worker.exitcode, 0)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
            queue.close()
        self.assertFalse(self.lock.exists())
        with mock.patch.object(cache, "_try_lock", side_effect=AssertionError("unexpected lock")):
            result = cache.load_or_compute(self.path, self.meta, self.fail)
        for key, value in _features().items():
            np.testing.assert_array_equal(result[key], value)

    def test_dead_local_pid_expired_remote_and_partial_lock_recovery(self):
        for mode in ("local", "remote", "partial"):
            with self.subTest(mode=mode):
                self.path.unlink(missing_ok=True)
                if mode == "local":
                    self.write_lock(pid=2**30)
                elif mode == "remote":
                    self.write_lock(host="other-host", created_at=time.time() - 901)
                else:
                    self.lock.write_text('{"token":')
                    os.utime(self.lock, (0, 0))

                def build():
                    record = json.loads(self.lock.read_text())
                    self.assertNotEqual(record["token"], "other")
                    self.assertEqual(record["pid"], os.getpid())
                    self.assertEqual(record["host"], socket.gethostname())
                    return _features()

                cache.load_or_compute(self.path, self.meta, build)
                self.assertTrue(self.path.is_file())
                self.assertFalse(self.lock.exists())

    def test_lock_replaced_before_cleanup_and_before_stale_recovery(self):
        def taken_over():
            self.write_lock(token="successor")
            return _features()

        cache.load_or_compute(self.path, self.meta, taken_over)
        self.assertEqual(json.loads(self.lock.read_text())["token"], "successor")
        self.assertFalse(self.path.exists())
        self.write_lock(host="old", created_at=0)

        def replace_while_checking(*args):
            next_lock = self.root / "next"
            next_lock.write_text(self.lock.read_text())
            os.replace(next_lock, self.lock)
            return True

        with mock.patch.object(cache, "_stale", side_effect=replace_while_checking):
            cache.load_or_compute(self.path, self.meta, _features)
        self.assertTrue(self.lock.exists())
        self.assertFalse(self.path.exists())

    def test_simultaneous_reclaimers_cannot_both_unlink_a_stale_lock(self):
        record = self.write_lock(host="other-host", created_at=0)
        with cache._owned_lock(self.lock, self.lock.stat(), record["token"]) as first:
            self.assertTrue(first)
            self.assertIsNone(cache._try_lock(self.lock))
            self.assertEqual(json.loads(self.lock.read_text()), record)
        cache.load_or_compute(self.path, self.meta, _features)
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.lock.exists())

    def test_existing_guard_falls_back_without_breaking_or_double_entering(self):
        record = self.write_lock(host="other-host", created_at=0)
        guard = self.lock.with_name(f".{self.lock.name}.ino{self.lock.stat().st_ino}.changing")
        guard.mkdir()
        os.utime(guard, (0, 0))
        with cache._owned_lock(self.lock, self.lock.stat(), record["token"], require_stale=True) as owned:
            self.assertFalse(owned)
        # An existing guard is never broken by pathname, preventing any multi-process guard race.
        self.assertTrue(guard.is_dir())
        self.assertTrue(self.lock.exists())
        compute = mock.Mock(side_effect=_features)
        cache.load_or_compute(self.path, self.meta, compute)
        compute.assert_called_once()
        self.assertFalse(self.path.exists())
        guard.rmdir()
        cache.load_or_compute(self.path, self.meta, _features)
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.lock.exists())

    def test_failed_lock_write_and_partial_token_none_inode_reuse_are_safe(self):
        # First fsync succeeds on tmp staging file, os.link triggers O_EXCL fallback,
        # second fsync fails inside O_EXCL fallback -> must unlink the lock via _owned_lock.
        with (
            mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")) as link_mock,
            mock.patch.object(cache.os, "fsync", side_effect=[None, OSError("disk full")]) as fsync_mock,
        ):
            compute = mock.Mock(side_effect=_features)
            cache.load_or_compute(self.path, self.meta, compute)
            compute.assert_called_once()
            link_mock.assert_called_once()
            self.assertEqual(fsync_mock.call_count, 2)
        self.assertFalse(self.lock.exists())

        # If a peer reclaims and replaces the lock during a stalled O_EXCL write failure,
        # cleanup must go through _owned_lock and preserve the peer's new lock.
        peer_record = dict(host="other-host", pid=99, token="peer-new", created_at=time.time())
        fsync_calls = [0]

        def peer_reclaims_then_fail(_fd):
            fsync_calls[0] += 1
            if fsync_calls[0] == 2:
                self.lock.unlink()
                self.lock.write_text(json.dumps(peer_record))
                raise OSError("stalled write failed")

        with (
            mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")),
            mock.patch.object(cache.os, "fsync", side_effect=peer_reclaims_then_fail),
            mock.patch.object(cache, "_owned_lock", wraps=cache._owned_lock) as owned_mock,
        ):
            compute = mock.Mock(side_effect=_features)
            cache.load_or_compute(self.path, self.meta, compute)
            compute.assert_called_once()
            owned_mock.assert_not_called()
        self.assertEqual(json.loads(self.lock.read_text()), peer_record)
        self.lock.unlink()

        # If a peer enters _owned_lock while our O_EXCL lock is still empty (token=None)
        # and holds the inode guard while we finish writing the token and fail fsync,
        # failure cleanup must contend on the SAME inode guard and NOT unlink the lock.
        real_write = cache.os.write
        stale_reclaimer_ctx = []
        fsync_calls = [0]

        def hold_empty_guard_before_write(fd, data):
            if self.lock.exists() and self.lock.stat().st_size == 0 and not stale_reclaimer_ctx:
                os.utime(self.lock, (0, 0))
                empty_stat, empty_rec = cache._snapshot(self.lock)
                self.assertIsNone(empty_rec.get("token"))
                ctx = cache._owned_lock(self.lock, empty_stat, None, require_stale=True)
                self.assertTrue(ctx.__enter__())
                stale_reclaimer_ctx.append(ctx)
            return real_write(fd, data)

        def fail_second_fsync(_fd):
            fsync_calls[0] += 1
            if fsync_calls[0] == 2:
                raise OSError("stalled write while empty-lock peer reclaiming")

        try:
            with (
                mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")),
                mock.patch.object(cache.os, "write", side_effect=hold_empty_guard_before_write),
                mock.patch.object(cache.os, "fsync", side_effect=fail_second_fsync),
                mock.patch.object(cache, "_owned_lock", wraps=cache._owned_lock) as owned_mock,
            ):
                compute = mock.Mock(side_effect=_features)
                cache.load_or_compute(self.path, self.meta, compute)
                compute.assert_called_once()
                # Once for the empty-lock reclaimer, once for the failed O_EXCL writer.
                self.assertEqual(owned_mock.call_count, 2)
            self.assertTrue(self.lock.exists())
        finally:
            if stale_reclaimer_ctx:
                stale_reclaimer_ctx[0].__exit__(None, None, None)
            self.lock.unlink(missing_ok=True)

        # Normal O_EXCL fallback succeeds across chunked os.write calls and publishes when os.link is unsupported.
        write_chunks = []

        def chunked_write(fd, data):
            chunk = bytes(data[:11])
            write_chunks.append(len(chunk))
            return real_write(fd, chunk)

        with (
            mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")) as link_mock,
            mock.patch.object(cache.os, "write", side_effect=chunked_write),
        ):
            cache.load_or_compute(self.path, self.meta, _features)
            link_mock.assert_called_once()
        self.assertGreater(len(write_chunks), 1)
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.lock.exists())
        self.path.unlink()

        # Zero-byte short write leaves an empty/partial lock (token=None) which must be cleaned up via _owned_lock.
        with (
            mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")),
            mock.patch.object(cache.os, "write", return_value=0),
            mock.patch.object(cache, "_owned_lock", wraps=cache._owned_lock) as owned_mock,
        ):
            compute = mock.Mock(side_effect=_features)
            cache.load_or_compute(self.path, self.meta, compute)
            compute.assert_called_once()
            owned_mock.assert_called_once()
            self.assertIsNone(owned_mock.call_args.args[2])
        self.assertFalse(self.lock.exists())

        # Failing os.fstat(fd) in O_EXCL fallback must still close the descriptor without leaking.
        real_fstat = cache.os.fstat
        real_close = cache.os.close
        fstat_calls = [0]
        closed_fds = []

        def fail_oexcl_fstat(fd):
            fstat_calls[0] += 1
            if fstat_calls[0] >= 2:
                raise OSError("transient NFS fstat failure")
            return real_fstat(fd)

        def track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        with (
            mock.patch.object(cache.os, "link", side_effect=OSError(cache.errno.EPERM, "no link")),
            mock.patch.object(cache.os, "fstat", side_effect=fail_oexcl_fstat),
            mock.patch.object(cache.os, "close", side_effect=track_close),
        ):
            compute = mock.Mock(side_effect=_features)
            cache.load_or_compute(self.path, self.meta, compute)
            compute.assert_called_once()
        self.assertEqual(len(closed_fds), 1)
        self.lock.unlink(missing_ok=True)

        # Transient error unlinking staging tmp after os.link succeeds must not leak the live lock.
        real_unlink = Path.unlink

        def flaky_unlink(path_self, *args, **kwargs):
            if path_self.name.endswith(".tmp"):
                raise OSError("transient NFS unlink failure")
            return real_unlink(path_self, *args, **kwargs)

        with mock.patch.object(Path, "unlink", flaky_unlink):
            cache.load_or_compute(self.path, self.meta, _features)
        self.assertTrue(self.path.is_file())
        self.assertFalse(self.lock.exists())
        for leftover in self.root.glob("*.tmp"):
            leftover.unlink()
        self.path.unlink()

        # A stale partial lock (token=None) must not let a late reclaimer unlink a fresh lock
        # even if the OS reuses the same inode before metadata is written.
        self.lock.write_text("")
        os.utime(self.lock, (0, 0))
        old_stat = self.lock.stat()
        self.lock.unlink()
        self.lock.write_text("")  # fresh mtime -> not stale
        fake_same_ino = mock.Mock(
            st_dev=old_stat.st_dev, st_ino=old_stat.st_ino,
            st_mtime=time.time(), st_mtime_ns=time.time_ns(), st_size=0,
        )
        with (
            mock.patch.object(cache, "_snapshot", return_value=(fake_same_ino, {})),
            mock.patch.object(cache.Path, "lstat", return_value=fake_same_ino),
        ):
            with cache._owned_lock(self.lock, old_stat, None, require_stale=True) as owned:
                self.assertFalse(owned)
        self.lock.unlink()

    def test_distinct_directories_sharing_explicit_cache_do_not_collide(self):
        dir_a, dir_b = self.root / "dir_a", self.root / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        ref_a, ref_b = dir_a / "ref.npz", dir_b / "ref.npz"
        payload = self.ref.read_bytes()
        ref_a.write_bytes(payload)
        ref_b.write_bytes(payload)
        mtime = (1700000000, 1700000000)
        os.utime(ref_a, mtime)
        os.utime(ref_b, mtime)
        shared_cache = self.root / "shared_cache.npz"
        meta_a = cache.cache_metadata(ref_a, 6, (3,), pool_dim=4, spatial_dim=3, cache_path=shared_cache)
        meta_b = cache.cache_metadata(ref_b, 6, (3,), pool_dim=4, spatial_dim=3, cache_path=shared_cache)
        self.assertNotEqual(meta_a["ref_relpath"], meta_b["ref_relpath"])
        cache.load_or_compute(shared_cache, meta_a, _features)
        compute_b = mock.Mock(side_effect=_features)
        cache.load_or_compute(shared_cache, meta_b, compute_b)
        compute_b.assert_called_once()

    def test_truncation_metadata_shape_dtype_and_nonfinite_are_misses(self):
        for issue in ("partial", "ref_relpath", "ref_size", "ref_mtime_ns", "device", "tf_version", "shape", "dtype", "nan"):
            with self.subTest(issue=issue):
                data, meta = _features(), self.meta.copy()
                if issue == "ref_relpath":
                    meta["ref_relpath"] = "other_dir/reference.npz"
                elif issue == "ref_size":
                    meta["ref_size"] += 4
                elif issue == "ref_mtime_ns":
                    meta["ref_mtime_ns"] += 1
                elif issue == "device":
                    meta["device"] = "gpu"
                elif issue == "tf_version":
                    meta["tf_version"] = "9.9.9"
                elif issue == "shape":
                    data["ref_radii"] = data["ref_radii"][:-1]
                elif issue == "dtype":
                    data["pool_acts"] = data["pool_acts"].astype(np.float64)
                elif issue == "nan":
                    data["sigma_s"][0, 0] = np.nan
                np.savez(self.path, metadata=json.dumps(meta), **data)
                if issue == "partial":
                    self.path.write_bytes(self.path.read_bytes()[:40])
                compute = mock.Mock(side_effect=_features)
                cache.load_or_compute(self.path, self.meta, compute)
                compute.assert_called_once()
                cache.load_or_compute(self.path, self.meta, self.fail)

    def test_recheck_after_acquiring_and_cleanup_on_failure(self):
        lock = cache._try_lock

        def just_published(path):
            np.savez(self.path, metadata=json.dumps(self.meta), **_features())
            return lock(path)

        with mock.patch.object(cache, "_try_lock", side_effect=just_published):
            cache.load_or_compute(self.path, self.meta, self.fail)
        before = self.path.read_bytes()
        with mock.patch.object(cache.os, "replace", side_effect=OSError("disk full")):
            result = cache.load_or_compute(self.path, dict(self.meta, ref_size=7), _features)
        np.testing.assert_array_equal(result["mu"], _features()["mu"])
        self.assertEqual(self.path.read_bytes(), before)
        self.path.unlink()
        with self.assertRaisesRegex(RuntimeError, "activation failure"):
            cache.load_or_compute(self.path, self.meta, mock.Mock(side_effect=RuntimeError("activation failure")))
        self.assertEqual(list(self.root.iterdir()), [self.ref])


def _metrics(text):
    values = []
    for label in ("FID", "Inception Score", "sFID", "Precision", "Recall"):
        value, = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith(label + ": ")]
        values.append(float(value))
    return np.array(values, dtype=np.float64)


@unittest.skipUnless(HAS_TF and (HERE / "classify_image_graph_def.pb").is_file(), "needs local TF and Inception")
class TensorFlowPipelineTests(unittest.TestCase):
    def test_directory_packed_cache_hits_and_busy_fallback_match_exactly(self):
        from evaluation import evaluator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, images = root / "ref.npz", root / "images"
            images.mkdir()
            rng = np.random.default_rng(1701)
            np.savez_compressed(ref, arr_0=rng.integers(0, 256, (6, 32, 32, 3), dtype=np.uint8))
            samples = rng.integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
            for i, image in enumerate(samples):
                Image.fromarray(image).save(images / f"img{i}_class{i}.png")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=tmp)
            command = [sys.executable, str(HERE / "run_eval.py"), str(images) + "/", "--count", "6",
                       "--size", "32", "32", "--ref-npz", str(ref), "--eval-device", "cpu"]
            subprocess.run(command, check=True, env=env)
            log = (root / "images_eval_openai.txt").read_text()
            self.assertIn("The command finished successfully.", log)
            self.assertIn("Saved reference cache:", log)
            expected = _metrics(log)
            self.assertTrue(np.isfinite(expected).all())
            packed = root / "images.npz"
            self.assertFalse(packed.exists())
            cache_file = root / "ref_eval_cache_cpu.npz"
            with np.load(cache_file) as data:
                self.assertEqual(data["pool_acts"].shape, (6, 2048))
                self.assertEqual(data["ref_radii"].shape, (6, 1))
                self.assertEqual(data["mu_s"].shape, (2023,))
                meta_saved = json.loads(str(data["metadata"]))
                self.assertEqual(meta_saved["num_ref_samples"], 6)
                self.assertEqual(meta_saved["device"], "cpu")
                self.assertEqual(meta_saved["tf_version"], evaluator.tf.__version__)
            run_eval.create_npz_from_images(images, str(packed), 6, (32, 32), False, ref)
            with np.load(packed) as data:
                np.testing.assert_array_equal(data["arr_0"], samples)

            def evaluate_packed(*flags):
                output = io.StringIO()
                argv = ["evaluator.py", str(ref), str(packed), "--device", "cpu", *flags]
                with evaluator.tf.Graph().as_default(), mock.patch.object(sys, "argv", argv), redirect_stdout(output):
                    evaluator.main()
                self.assertEqual(_metrics(output.getvalue()).tobytes(), expected.tobytes())
                return output.getvalue()

            read = evaluator.Evaluator.read_activations
            radii = evaluator.ManifoldEstimator.manifold_radii
            with (
                mock.patch.object(evaluator.Evaluator, "read_activations", autospec=True, side_effect=read) as calls,
                mock.patch.object(evaluator.ManifoldEstimator, "manifold_radii", autospec=True, side_effect=radii) as knn,
            ):
                self.assertIn("Using reference cache:", evaluate_packed())
                self.assertEqual([c.args[1] for c in calls.call_args_list], [str(packed)])
                knn.assert_called_once()

            custom = root / "custom.npz"
            lock = Path(str(custom) + ".lock")
            content = json.dumps(dict(host="other-host", pid=1, token="peer", created_at=time.time()))
            lock.write_text(content)
            self.assertIn("computing reference directly", evaluate_packed("--ref-cache", str(custom)))
            self.assertEqual(lock.read_text(), content)
            self.assertFalse(custom.exists())
            lock.unlink()
            prepare = [sys.executable, str(HERE / "evaluator.py"), str(ref), "--device", "cpu",
                       "--prepare-ref-cache", "--ref-cache", str(custom)]
            subprocess.run(prepare, check=True, env=env)
            self.assertTrue(custom.is_file())
            self.assertFalse(lock.exists())

    def test_existing_statistics_and_optional_reference_radii(self):
        from evaluation import evaluator

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.npz"
            data = _features()
            np.savez(path, **data)
            ev = object.__new__(evaluator.Evaluator)
            ev.read_activations = mock.Mock(return_value=(data["pool_acts"], None))
            ev.manifold_estimator = mock.Mock()
            ev.manifold_estimator.manifold_radii.return_value = data["ref_radii"]
            ref = evaluator._compute_reference(ev, path)
            for key, array in data.items():
                np.testing.assert_array_equal(ref[key], array)
            ev.manifold_estimator.evaluate_pr.return_value = ([1.0], [0.5])
            ev.manifold_estimator.manifold_radii.reset_mock()
            self.assertEqual(ev.compute_prec_recall(ref["pool_acts"], ref["pool_acts"]), (1.0, 0.5))
            self.assertEqual(ev.manifold_estimator.manifold_radii.call_count, 2)
