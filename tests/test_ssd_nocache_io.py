"""Unit tests for 16 KiB aligned F_NOCACHE safetensors I/O and bounded parallel pread."""
from __future__ import annotations

import ctypes
import mmap
import os
import struct
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

from omlx.cache.paged_cache import BlockTable, PagedCacheManager
from omlx.cache.paged_ssd_cache import (
    PagedSSDCacheManager,
    _ST_DTYPE_TO_NP,
    _extract_tensor_bytes,
    _write_safetensors_no_mx,
)
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.cache.safetensors_nocache import (
    PAGE_SIZE,
    RawSafetensorsPayload,
    UnsupportedSafetensorsDtypeError,
    load_safetensors_nocache,
    materialize_safetensors_to_mx,
    read_safetensors_metadata_nocache,
    read_safetensors_raw_nocache,
    write_safetensors_nocache,
)


def _mincore_pages(path: Path) -> tuple[int, int]:
    """Return (resident_pages, total_pages) via POSIX mincore() on macOS."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    size = path.stat().st_size
    if size == 0:
        return 0, 0
    total_pages = (size + PAGE_SIZE - 1) // PAGE_SIZE
    fd = os.open(str(path), os.O_RDONLY)
    ptr = libc.mmap(None, size, 1, 1, fd, 0)
    try:
        assert ptr != ctypes.c_void_p(-1).value
        vec = (ctypes.c_ubyte * total_pages)()
        assert libc.mincore(ptr, size, vec) == 0
        return sum(1 for b in vec if (b & 1) != 0), total_pages
    finally:
        libc.munmap(ptr, size)
        os.close(fd)


def _invalidate_ubc(path: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_longlong,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    size = path.stat().st_size
    if size == 0:
        return
    fd = os.open(str(path), os.O_RDONLY)
    ptr = libc.mmap(None, size, 1, 1, fd, 0)
    try:
        assert ptr != ctypes.c_void_p(-1).value
        assert libc.msync(ptr, size, 0x0002) == 0  # MS_INVALIDATE
    finally:
        libc.munmap(ptr, size)
        os.close(fd)


def _legacy_write_8b(
    path: Path,
    tensors_raw: dict[str, tuple[bytes, str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> None:
    import json

    offset = 0
    header_tensors = {}
    all_data = []
    for name, (raw, dtype_str, shape) in tensors_raw.items():
        header_tensors[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        all_data.append(raw)
        offset += len(raw)
    header_dict = dict(header_tensors)
    if metadata:
        header_dict["__metadata__"] = metadata
    hdr_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    pad = (8 - len(hdr_json) % 8) % 8
    hdr_json += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_json)))
        f.write(hdr_json)
        for d in all_data:
            f.write(d)
        f.flush()
        os.fsync(f.fileno())


def test_header_16k_alignment_non_page_tail_empty_and_all_dtypes(tmp_path):
    """Verify 16 KiB header alignment, non-page tail, empty tensor, and all 12 dtypes."""
    samples = {
        "f16": mx.array([[1.5, -2.25]], dtype=mx.float16),
        "f32": mx.array([3.14159, -0.5, 2.0], dtype=mx.float32),
        "bf16": mx.array([1.0, -3.5, 7.25], dtype=mx.bfloat16),
        "i8": mx.array([-128, 0, 127], dtype=mx.int8),
        "i16": mx.array([-1024, 1024], dtype=mx.int16),
        "i32": mx.array([-100000, 100000], dtype=mx.int32),
        "i64": mx.array([-(10**12), 10**12], dtype=mx.int64),
        "u8": mx.array([0, 17, 255], dtype=mx.uint8),
        "u16": mx.array([0, 65535], dtype=mx.uint16),
        "u32": mx.array([0, 2**31], dtype=mx.uint32),
        "u64": mx.array([0, 2**40], dtype=mx.uint64),
        "bool": mx.array([True, False, True], dtype=mx.bool_),
        "empty": mx.zeros((0, 4), dtype=mx.float16),
        "odd_tail": mx.arange(0, 777, dtype=mx.uint8),
    }
    mx.eval(*samples.values())

    tensors_raw = {k: _extract_tensor_bytes(v) for k, v in samples.items()}
    meta = {"block_hash": "deadbeef", "omlx_cache_format_version": "3"}
    out_file = tmp_path / "all_dtypes.safetensors"

    written_size = write_safetensors_nocache(str(out_file), tensors_raw, meta)
    assert out_file.stat().st_size == written_size
    assert written_size % PAGE_SIZE != 0  # odd tail preserved cleanly

    hdr_len = struct.unpack("<Q", out_file.read_bytes()[:8])[0]
    if sys.platform == "darwin":
        assert (8 + hdr_len) % PAGE_SIZE == 0
    else:
        assert hdr_len % 8 == 0

    meta_only = read_safetensors_metadata_nocache(out_file)
    assert meta_only == meta

    # Roundtrip via both mx.load and load_safetensors_nocache
    mx_arrays, mx_meta = mx.load(str(out_file), return_metadata=True)
    nc_arrays, nc_meta = load_safetensors_nocache(out_file, mx, _ST_DTYPE_TO_NP)
    assert mx_meta == meta
    assert nc_meta == meta

    for name, orig in samples.items():
        assert mx.array_equal(mx_arrays[name], orig).item()
        assert mx.array_equal(nc_arrays[name], orig).item()
        assert nc_arrays[name].dtype == orig.dtype
        assert nc_arrays[name].shape == orig.shape


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS UBC / mincore check")
def test_macos_ubc_nocache_write_metadata_and_read(tmp_path, monkeypatch):
    """Verify F_NOCACHE avoids UBC pollution on write, header scan, 16K & legacy 8B read."""
    # 32 MiB non-page-multiple payload (32 MiB - 123 B)
    raw_bytes = os.urandom(32 * 1024 * 1024 - 123)
    tensors_raw = {"payload": (raw_bytes, "U8", [len(raw_bytes)])}
    meta = {"block_hash": "ab" * 16, "omlx_cache_format_version": "3"}

    f_cached = tmp_path / "cached_8b.safetensors"
    monkeypatch.setenv("OMLX_SSD_NOCACHE_WRITE", "0")
    _write_safetensors_no_mx(str(f_cached), tensors_raw, meta)
    res_c, tot_c = _mincore_pages(f_cached)
    assert res_c / tot_c > 0.90

    f_nocache = tmp_path / "nocache_16k.safetensors"
    monkeypatch.setenv("OMLX_SSD_NOCACHE_WRITE", "1")
    _write_safetensors_no_mx(str(f_nocache), tensors_raw, meta)
    res_nc, tot_nc = _mincore_pages(f_nocache)
    assert res_nc / tot_nc < 0.05

    # Invalidate both and check zero UBC after metadata scan & pread load
    for test_file in (f_nocache, f_cached):
        _invalidate_ubc(test_file)
        assert _mincore_pages(test_file)[0] == 0

        got_meta = read_safetensors_metadata_nocache(test_file)
        assert got_meta["block_hash"] == meta["block_hash"]
        assert _mincore_pages(test_file)[0] == 0

        arrays, loaded_meta = load_safetensors_nocache(test_file, mx, _ST_DTYPE_TO_NP)
        assert loaded_meta["omlx_cache_format_version"] == "3"
        assert arrays["payload"].nbytes == len(raw_bytes)
        assert _mincore_pages(test_file)[0] == 0


def test_corrupt_truncated_and_oversized_header_rejected(tmp_path):
    """Corrupt headers / truncated files raise cleanly without leaking mmaps."""
    tiny = tmp_path / "tiny.safetensors"
    tiny.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError):
        read_safetensors_metadata_nocache(tiny)
    with pytest.raises(ValueError):
        read_safetensors_raw_nocache(tiny)

    huge = tmp_path / "huge_hdr.safetensors"
    huge.write_bytes(struct.pack("<Q", 128 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError):
        read_safetensors_metadata_nocache(huge)
    with pytest.raises(ValueError):
        read_safetensors_raw_nocache(huge)

    oob = tmp_path / "oob_tensor.safetensors"
    hdr = b'{"t":{"dtype":"U8","shape":[16],"data_offsets":[0,9999]}}   '
    pad = (8 - len(hdr) % 8) % 8
    hdr += b" " * pad
    oob.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(ValueError):
        read_safetensors_raw_nocache(oob)


def test_unsupported_dtype_fallback_closes_payload(tmp_path, monkeypatch):
    """Unsupported dtype raises UnsupportedSafetensorsDtypeError, closes payload, and falls back."""
    p = tmp_path / "fp8_like.safetensors"
    _legacy_write_8b(
        p,
        {"u": (b"\x01\x02\x03\x04", "U8", [4])},
        {"omlx_cache_format_version": "3"},
    )
    payload = read_safetensors_raw_nocache(p)
    mm_closed = {"called": False}
    orig_close = payload.close

    def _spy_close():
        mm_closed["called"] = True
        orig_close()

    payload.close = _spy_close  # type: ignore[method-assign]
    with pytest.raises(UnsupportedSafetensorsDtypeError):
        materialize_safetensors_to_mx(payload, mx, {"F32": _ST_DTYPE_TO_NP["F32"]})
    assert mm_closed["called"] is True

    # Also verify PagedSSDCacheManager._load_safetensors_file falls back cleanly to mx.load
    mgr = PagedSSDCacheManager(cache_dir=tmp_path / "mgr", max_size_bytes=1024**3)
    try:
        t = mx.ones((2, 2), dtype=mx.float32)
        mx.eval(t)
        f_ok = tmp_path / "fallback.safetensors"
        write_safetensors_nocache(str(f_ok), {"x": _extract_tensor_bytes(t)}, {"k": "v"})
        monkeypatch.setenv("OMLX_SSD_NOCACHE_READ", "1")
        with patch(
            "omlx.cache.paged_ssd_cache.load_safetensors_nocache",
            side_effect=UnsupportedSafetensorsDtypeError("F8_E4M3"),
        ), patch("mlx.core.load", wraps=mx.load) as spy_mx_load:
            arrs, meta = mgr._load_safetensors_file(f_ok)
            assert spy_mx_load.call_count == 1
            assert meta["k"] == "v"
            assert mx.array_equal(arrs["x"], t).item()
    finally:
        mgr.close()


def test_paged_ssd_parallel_pread_and_prefix_reconstruct(tmp_path, monkeypatch):
    """Parallel pread never calls mx.load, never spawns Metal in workers, and closes payloads on break."""
    monkeypatch.setenv("OMLX_SSD_NOCACHE_WRITE", "1")
    monkeypatch.setenv("OMLX_SSD_NOCACHE_READ", "1")
    monkeypatch.setenv("OMLX_SSD_READ_WORKERS", "4")

    cache_dir = tmp_path / "ssd_cache"
    mgr = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=1024**3,
        hot_cache_max_bytes=0,
    )
    assert not hasattr(mgr, "_load_executor")

    hashes: list[bytes] = []
    expected: dict[bytes, mx.array] = {}
    for i in range(6):
        bh = f"nocache_block_{i:04d}".encode()
        k = mx.full((1, 2, 16, 8), float(i + 1), dtype=mx.bfloat16)
        v = mx.full((1, 2, 16, 8), float(i + 10), dtype=mx.bfloat16)
        mx.eval(k, v)
        expected[bh] = (k, v)
        assert mgr.save_block(
            block_hash=bh,
            cache_data=[(k, v)],
            token_count=16,
            model_name="test-m",
            layer_cache_types=["KVCache"],
        )
        hashes.append(bh)
    mgr.close()

    # Re-open cold with hot cache enabled for preload test
    mgr2 = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=1024**3,
        hot_cache_max_bytes=256 * 1024**2,
    )
    assert not hasattr(mgr2, "_load_executor")
    caller_thread = threading.current_thread()
    mat_threads: list[threading.Thread] = []

    import omlx.cache.paged_ssd_cache as ssd_mod

    orig_mat = ssd_mod.materialize_safetensors_to_mx

    def _spy_mat(*args, **kwargs):
        mat_threads.append(threading.current_thread())
        return orig_mat(*args, **kwargs)

    try:
        with patch("mlx.core.load", side_effect=AssertionError("mx.load must not run")), patch(
            "omlx.cache.paged_ssd_cache.materialize_safetensors_to_mx",
            side_effect=_spy_mat,
        ):
            loaded_n = mgr2.preload_matched_blocks(hashes)
        assert loaded_n == 6
        assert len(mat_threads) == 6
        assert all(t is caller_thread for t in mat_threads)
        for bh in hashes:
            got = mgr2.load_block(bh)
            assert got is not None
            assert mx.array_equal(got[0][0], expected[bh][0]).item()
            assert mx.array_equal(got[0][1], expected[bh][1]).item()
    finally:
        mgr2.close()

    # Now test BlockAwarePrefixCache.reconstruct_cache cold pread (hot_cache=0), full hit & mid-chain corrupt break
    mgr3 = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=1024**3,
        hot_cache_max_bytes=0,
    )
    opened_payloads: list[RawSafetensorsPayload] = []

    orig_raw = ssd_mod.read_safetensors_raw_nocache

    def _track_raw(path):
        p = orig_raw(path)
        opened_payloads.append(p)
        return p

    try:
        paged = PagedCacheManager(block_size=16, max_blocks=32)
        block_ids = []
        for bh in hashes:
            blk = paged.allocate_block()
            blk.block_hash = bh
            blk.token_count = 16
            block_ids.append(blk.block_id)
        model = MagicMock()
        prefix_cache = BlockAwarePrefixCache(model, paged, mgr3)
        bt = BlockTable(request_id="req-full", block_ids=list(block_ids), num_tokens=96)

        with patch("mlx.core.load", side_effect=AssertionError("mx.load must not run")), patch.object(
            ssd_mod, "read_safetensors_raw_nocache", side_effect=_track_raw
        ):
            reconstructed = prefix_cache.reconstruct_cache(bt)
        assert reconstructed is not None
        assert len(bt.block_ids) == 6
        assert len(opened_payloads) == 6
        assert all(p.mm is None for p in opened_payloads)  # zero leaks

        # Corrupt block #2 and ensure reconstruct stops cleanly AND closes any unconsumed prefetched payloads
        opened_payloads.clear()
        corrupt_meta = mgr3._index.get(hashes[2])
        assert corrupt_meta is not None
        corrupt_meta.file_path.write_bytes(b"broken-safetensors")
        bt_partial = BlockTable(
            request_id="req-partial", block_ids=list(block_ids), num_tokens=96
        )
        with patch.object(
            ssd_mod, "read_safetensors_raw_nocache", side_effect=_track_raw
        ):
            partial = prefix_cache.reconstruct_cache(bt_partial)
        assert partial is not None
        assert len(bt_partial.block_ids) == 2
        assert all(p.mm is None for p in opened_payloads)
        assert not mgr3.has_block(hashes[2])
    finally:
        mgr3.close()


def test_scheduler_skips_warm_files_when_nocache_read_enabled(monkeypatch):
    """_should_defer_for_ssd_prefetch skips buffered warm_files when pread is active."""
    from omlx.scheduler import Scheduler

    sched = Scheduler.__new__(Scheduler)
    sched.block_aware_cache = MagicMock()
    sched.paged_ssd_cache_manager = MagicMock()
    sched._prefix_cache_prepared = set()
    sched._ssd_prefetches = {}

    monkeypatch.setenv("OMLX_SSD_NOCACHE_READ", "1")
    req = MagicMock(request_id="req-nocache-1")
    assert Scheduler._should_defer_for_ssd_prefetch(sched, req) is False
    sched.block_aware_cache.ssd_prefetch_candidates.assert_not_called()


def test_darwin_defaults_and_kill_switches(monkeypatch):
    """All three F_NOCACHE paths default ON on macOS and respect '=0' kill switches."""
    from omlx.cache.safetensors_nocache import (
        nocache_header_scan_enabled,
        nocache_read_enabled,
        nocache_write_enabled,
    )

    for env_name in (
        "OMLX_SSD_NOCACHE_WRITE",
        "OMLX_SSD_NOCACHE_HEADER_SCAN",
        "OMLX_SSD_NOCACHE_READ",
    ):
        monkeypatch.delenv(env_name, raising=False)

    expected = sys.platform == "darwin"
    assert nocache_write_enabled() is expected
    assert nocache_header_scan_enabled() is expected
    assert nocache_read_enabled() is expected

    for env_name, getter in (
        ("OMLX_SSD_NOCACHE_WRITE", nocache_write_enabled),
        ("OMLX_SSD_NOCACHE_HEADER_SCAN", nocache_header_scan_enabled),
        ("OMLX_SSD_NOCACHE_READ", nocache_read_enabled),
    ):
        monkeypatch.setenv(env_name, "0")
        assert getter() is False


