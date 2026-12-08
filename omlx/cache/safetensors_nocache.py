"""16 KiB page-aligned ``F_NOCACHE`` safetensors I/O helpers for macOS Apple Silicon.

Designed to avoid macOS Unified Buffer Cache (UBC) pollution and allow parallel
pure-C ``libc.pread`` cold block reads on background threads without ever
touching Metal or MLX from worker threads.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import mmap
import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


IS_DARWIN = sys.platform == "darwin"
PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else 16384
F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else None
F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45) if fcntl is not None else None
DEFAULT_IO_CHUNK_BYTES = 4 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024


class UnsupportedSafetensorsDtypeError(ValueError):
    """Raised when a safetensors payload uses a dtype unsupported by numpy bridge."""


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


def nocache_write_enabled() -> bool:
    """Return True when F_NOCACHE + page-aligned safetensors write is enabled."""
    return _parse_bool_env("OMLX_SSD_NOCACHE_WRITE", IS_DARWIN)


def nocache_header_scan_enabled() -> bool:
    """Return True when header-only non-MLX metadata scan is enabled."""
    return _parse_bool_env("OMLX_SSD_NOCACHE_HEADER_SCAN", IS_DARWIN)


def nocache_read_enabled() -> bool:
    """Return True when opt-in parallel F_NOCACHE pread loading is enabled."""
    return _parse_bool_env("OMLX_SSD_NOCACHE_READ", False)


def nocache_read_workers() -> int:
    """Return bounded worker count (1..16) for parallel SSD pread prefetch."""
    raw = os.environ.get("OMLX_SSD_READ_WORKERS", "4")
    try:
        val = int(raw)
    except (TypeError, ValueError):
        val = 4
    return max(1, min(16, val))


def _align_up(value: int, align: int = PAGE_SIZE) -> int:
    return ((value + align - 1) // align) * align


def _init_libc():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        ]
        libc.pread.restype = ctypes.c_ssize_t
        libc.pwrite.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        ]
        libc.pwrite.restype = ctypes.c_ssize_t
        return libc
    except Exception:  # pragma: no cover - non-POSIX fallback
        return None


_LIBC = _init_libc()


def _apply_nocache_flags(fd: int, *, disable_rdahead: bool = False) -> None:
    if not IS_DARWIN or fcntl is None:
        return
    if disable_rdahead and F_RDAHEAD is not None:
        try:
            fcntl.fcntl(fd, F_RDAHEAD, 0)
        except OSError:
            pass
    if F_NOCACHE is not None:
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        except OSError:
            pass


def _pwrite_exact_aligned(fd: int, ptr: int, size: int, offset: int) -> None:
    if _LIBC is None:
        raise RuntimeError("libc.pwrite unavailable")
    done = 0
    while done < size:
        n = int(_LIBC.pwrite(fd, ptr + done, size - done, offset + done))
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            raise OSError("pwrite returned 0 bytes")
        done += n


def _pread_exact_aligned(
    fd: int, ptr: int, req_size: int, offset: int, valid_end: int
) -> None:
    """Read aligned `req_size` bytes while stopping cleanly once `valid_end` is reached."""
    if _LIBC is None:
        raise RuntimeError("libc.pread unavailable")
    target_end = min(offset + req_size, valid_end)
    done = 0
    while offset + done < target_end:
        n = int(_LIBC.pread(fd, ptr + done, req_size - done, offset + done))
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            raise EOFError(
                f"Unexpected EOF at offset={offset + done} < valid_end={target_end}"
            )
        done += n


def _parse_header_from_buffer(
    buf_view: memoryview, file_size: int
) -> tuple[int, int, dict[str, tuple[str, list[int], int, int]], dict[str, str]]:
    if file_size < 8 or len(buf_view) < 8:
        raise ValueError(f"Invalid safetensors file size: {file_size}")
    hdr_len = struct.unpack_from("<Q", buf_view, 0)[0]
    if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES or 8 + hdr_len > file_size:
        raise ValueError(
            f"Invalid safetensors header length {hdr_len} for file size {file_size}"
        )
    data_offset = 8 + hdr_len
    if len(buf_view) < data_offset:
        raise ValueError("Buffer shorter than safetensors header")

    hdr = json.loads(bytes(buf_view[8:data_offset]).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("Safetensors header must decode to a JSON object")

    raw_meta = hdr.get("__metadata__")
    metadata: dict[str, str] = {}
    if isinstance(raw_meta, dict):
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

    data_len = file_size - data_offset
    tensor_entries: dict[str, tuple[str, list[int], int, int]] = {}
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"Malformed tensor header entry: {name!r}")
        dtype_str = str(info["dtype"])
        shape = [int(dim) for dim in info["shape"]]
        offsets = info["data_offsets"]
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            raise ValueError(f"Malformed data_offsets for tensor {name!r}")
        start = int(offsets[0])
        end = int(offsets[1])
        if start < 0 or end < start or end > data_len:
            raise ValueError(
                f"Out-of-bounds tensor offsets [{start}, {end}] for {name!r} "
                f"(data_len={data_len})"
            )
        tensor_entries[name] = (dtype_str, shape, start, end)

    return hdr_len, data_offset, tensor_entries, metadata


def write_safetensors_nocache(
    path: str,
    tensors_raw: dict[str, tuple[bytes, str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> int:
    """Write safetensors with 16 KiB aligned header and ``F_NOCACHE`` bypass."""
    offset = 0
    header_tensors: dict[str, Any] = {}
    all_data: list[bytes | memoryview] = []

    for name, (raw, dtype_str, shape) in tensors_raw.items():
        raw_len = len(raw)
        header_tensors[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + raw_len],
        }
        all_data.append(raw)
        offset += raw_len

    header_dict = dict(header_tensors)
    if metadata:
        header_dict["__metadata__"] = metadata

    header_json = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    # Pad so (8 + len(header_json) + pad) is an integer multiple of PAGE_SIZE.
    # Because PAGE_SIZE (16384 on Apple Silicon) is divisible by 8, the safetensors
    # 8-byte header alignment requirement is also preserved for mx.load().
    align = PAGE_SIZE if (IS_DARWIN and _LIBC is not None and PAGE_SIZE >= 8 and PAGE_SIZE % 8 == 0) else 8
    pad = (align - ((8 + len(header_json)) % align)) % align
    header_padded_len = len(header_json) + pad
    header_bytes = struct.pack("<Q", header_padded_len) + header_json + (b" " * pad)
    exact_size = len(header_bytes) + offset

    if _LIBC is None:
        with open(path, "wb") as f:
            _apply_nocache_flags(f.fileno(), disable_rdahead=False)
            f.write(header_bytes)
            for chunk in all_data:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        return exact_size

    buf_size = min(DEFAULT_IO_CHUNK_BYTES, max(PAGE_SIZE, _align_up(exact_size, PAGE_SIZE)))
    mm = mmap.mmap(-1, buf_size)
    mm_view = memoryview(mm)
    c_buf = ctypes.c_char.from_buffer(mm)
    ptr = ctypes.addressof(c_buf)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        _apply_nocache_flags(fd, disable_rdahead=False)
        file_off = 0
        buf_fill = 0

        def _flush_buf(final: bool = False) -> None:
            nonlocal file_off, buf_fill
            if buf_fill == 0:
                return
            write_len = _align_up(buf_fill, PAGE_SIZE) if final else buf_fill
            if write_len > buf_fill:
                mm_view[buf_fill:write_len] = b"\x00" * (write_len - buf_fill)
            _pwrite_exact_aligned(fd, ptr, write_len, file_off)
            file_off += buf_fill
            buf_fill = 0

        for part in [header_bytes, *all_data]:
            mv = memoryview(part)
            try:
                pos = 0
                plen = len(mv)
                while pos < plen:
                    space = buf_size - buf_fill
                    take = min(space, plen - pos)
                    mm_view[buf_fill : buf_fill + take] = mv[pos : pos + take]
                    buf_fill += take
                    pos += take
                    if buf_fill == buf_size:
                        _flush_buf(final=False)
            finally:
                mv.release()

        _flush_buf(final=True)
        if file_off != exact_size:
            raise AssertionError(
                f"Safetensors write size mismatch: {file_off} != {exact_size}"
            )
        if exact_size % PAGE_SIZE != 0:
            os.ftruncate(fd, exact_size)
        os.fsync(fd)
    finally:
        os.close(fd)
        del c_buf
        mm_view.release()
        mm.close()

    return exact_size


def read_safetensors_metadata_nocache(path: str | Path) -> dict[str, str]:
    """Read only the JSON ``__metadata__`` header using ``F_NOCACHE`` and zero MLX."""
    if _LIBC is None:
        with open(path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise ValueError(f"Truncated safetensors header in {path}")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
                raise ValueError(f"Invalid header length {hdr_len} in {path}")
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) < hdr_len:
                raise ValueError(f"Truncated safetensors header in {path}")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError("Safetensors header must be JSON object")
        raw_meta = hdr.get("__metadata__")
        return {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}

    fd = os.open(str(path), os.O_RDONLY)
    first_mm = None
    first_view = None
    first_cbuf = None
    full_mm = None
    full_view = None
    full_cbuf = None
    try:
        _apply_nocache_flags(fd, disable_rdahead=True)
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file size {file_size}: {path}")

        first_mm = mmap.mmap(-1, PAGE_SIZE)
        first_view = memoryview(first_mm)
        first_cbuf = ctypes.c_char.from_buffer(first_mm)
        first_ptr = ctypes.addressof(first_cbuf)
        _pread_exact_aligned(fd, first_ptr, PAGE_SIZE, 0, file_size)

        hdr_len = struct.unpack_from("<Q", first_view, 0)[0]
        if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES or 8 + hdr_len > file_size:
            raise ValueError(
                f"Invalid safetensors header length {hdr_len} for file size {file_size}: {path}"
            )
        hdr_end = 8 + hdr_len
        if hdr_end <= PAGE_SIZE:
            hdr_bytes = bytes(first_view[8:hdr_end])
        else:
            aligned_hdr_bytes = _align_up(hdr_end, PAGE_SIZE)
            full_mm = mmap.mmap(-1, aligned_hdr_bytes)
            full_view = memoryview(full_mm)
            full_cbuf = ctypes.c_char.from_buffer(full_mm)
            full_ptr = ctypes.addressof(full_cbuf)
            full_view[:PAGE_SIZE] = first_view[:PAGE_SIZE]
            off = PAGE_SIZE
            while off < aligned_hdr_bytes:
                req = min(DEFAULT_IO_CHUNK_BYTES, aligned_hdr_bytes - off)
                _pread_exact_aligned(fd, full_ptr + off, req, off, file_size)
                off += req
            hdr_bytes = bytes(full_view[8:hdr_end])

        hdr = json.loads(hdr_bytes.decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"Safetensors header must be JSON object: {path}")
        raw_meta = hdr.get("__metadata__")
        if isinstance(raw_meta, dict):
            return {str(k): str(v) for k, v in raw_meta.items()}
        return {}
    finally:
        if full_cbuf is not None:
            del full_cbuf
        if full_view is not None:
            full_view.release()
        if full_mm is not None:
            full_mm.close()
        if first_cbuf is not None:
            del first_cbuf
        if first_view is not None:
            first_view.release()
        if first_mm is not None:
            first_mm.close()
        os.close(fd)


class RawSafetensorsPayload:
    """Holds a page-aligned raw safetensors buffer until materialized on the main thread."""

    def __init__(
        self,
        file_path: Path,
        mm: mmap.mmap,
        file_size: int,
        data_offset: int,
        tensor_entries: dict[str, tuple[str, list[int], int, int]],
        metadata: dict[str, str],
    ) -> None:
        self.file_path = file_path
        self.mm: mmap.mmap | None = mm
        self.file_size = file_size
        self.data_offset = data_offset
        self.tensor_entries = tensor_entries
        self.metadata = metadata

    def close(self) -> None:
        mm = self.mm
        if mm is not None:
            self.mm = None
            mm.close()


def read_safetensors_raw_nocache(path: str | Path) -> RawSafetensorsPayload:
    """Read an entire safetensors file with ``F_NOCACHE`` into a raw anonymous mmap.

    Pure C/OS I/O with zero MLX or Metal calls; safe inside worker threads.
    """
    if _LIBC is None:
        raise RuntimeError("libc.pread unavailable for F_NOCACHE raw read")

    file_path = Path(path)
    fd = os.open(str(file_path), os.O_RDONLY)
    mm: mmap.mmap | None = None
    mm_view: memoryview | None = None
    c_buf = None
    keep_mm = False
    try:
        _apply_nocache_flags(fd, disable_rdahead=True)
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            raise ValueError(f"Invalid safetensors file size {file_size}: {file_path}")
        aligned_size = _align_up(file_size, PAGE_SIZE)
        mm = mmap.mmap(-1, aligned_size)
        mm_view = memoryview(mm)
        c_buf = ctypes.c_char.from_buffer(mm)
        ptr = ctypes.addressof(c_buf)

        off = 0
        while off < aligned_size:
            req = min(DEFAULT_IO_CHUNK_BYTES, aligned_size - off)
            _pread_exact_aligned(fd, ptr + off, req, off, file_size)
            off += req

        _, data_offset, tensor_entries, metadata = _parse_header_from_buffer(
            mm_view, file_size
        )
        del c_buf
        c_buf = None
        mm_view.release()
        mm_view = None
        keep_mm = True
        return RawSafetensorsPayload(
            file_path=file_path,
            mm=mm,
            file_size=file_size,
            data_offset=data_offset,
            tensor_entries=tensor_entries,
            metadata=metadata,
        )
    finally:
        if c_buf is not None:
            del c_buf
        if mm_view is not None:
            mm_view.release()
        if mm is not None and not keep_mm:
            mm.close()
        os.close(fd)


def materialize_safetensors_to_mx(
    payload: RawSafetensorsPayload,
    mx_mod: Any,
    st_dtype_to_np: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Convert a ``RawSafetensorsPayload`` into materialized ``mx.array`` tensors.

    MUST run on the caller/inference thread. Always closes ``payload`` before
    returning or raising.
    """
    try:
        if payload.mm is None:
            raise ValueError("RawSafetensorsPayload buffer already closed")
        for _name, (dtype_str, _shape, _start, _end) in payload.tensor_entries.items():
            if dtype_str not in st_dtype_to_np:
                raise UnsupportedSafetensorsDtypeError(
                    f"Unsupported safetensors dtype {dtype_str!r} in {payload.file_path}"
                )

        arrays: dict[str, Any] = {}
        base_mv = memoryview(payload.mm)
        try:
            for name, (dtype_str, shape, start, end) in payload.tensor_entries.items():
                np_dtype = st_dtype_to_np[dtype_str]
                if start == end:
                    np_empty = np.empty(shape, dtype=np_dtype)
                    arr = mx_mod.array(np_empty)
                    if dtype_str == "BF16":
                        arr = arr.view(mx_mod.bfloat16)
                    arrays[name] = arr
                    continue

                mv = base_mv[payload.data_offset + start : payload.data_offset + end]
                np_arr = None
                try:
                    np_arr = np.frombuffer(mv, dtype=np_dtype).reshape(shape)
                    arr = mx_mod.array(np_arr)
                    if dtype_str == "BF16":
                        arr = arr.view(mx_mod.bfloat16)
                    arrays[name] = arr
                finally:
                    if np_arr is not None:
                        del np_arr
                    mv.release()
        finally:
            base_mv.release()

        if arrays:
            mx_mod.eval(*arrays.values())
        return arrays, dict(payload.metadata)
    finally:
        payload.close()


def load_safetensors_nocache(
    path: str | Path,
    mx_mod: Any,
    st_dtype_to_np: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Read and materialize a safetensors file using ``F_NOCACHE``."""
    payload = read_safetensors_raw_nocache(path)
    return materialize_safetensors_to_mx(payload, mx_mod, st_dtype_to_np)
