# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("chunks", [0, 75 * 512, 75 * 512 + 1, 75 * 512 * 2 + 1])
def test_chunked_copy_tiles_large_metadata_batches(chunks):
    """Exercise the production grid across shared-memory tile boundaries."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is required")

    repo = Path(__file__).resolve().parents[3]
    kernel_source = (
        repo / "megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu"
    ).read_text()
    kernel = cp.RawKernel(kernel_source, "chunked_batched_copy_kernel", options=("-std=c++11",))

    row_width = 64
    rows = max(1, chunks)
    src = (cp.arange(rows * row_width, dtype=cp.int32) % 251).astype(cp.uint8)
    src = src.reshape(rows, row_width)
    dst = cp.full((rows, row_width), 255, dtype=cp.uint8)
    indices = cp.arange(chunks, dtype=cp.uint64)
    # Alternate aligned and unaligned addresses, and include vector-copy tails.
    offsets = indices * row_width + indices % 2
    sizes = cp.where(indices % 3 == 0, 7, 37).astype(cp.uint64)
    src_addrs = offsets + cp.uint64(src.data.ptr)
    dst_addrs = offsets + cp.uint64(dst.data.ptr)

    cols = cp.arange(row_width, dtype=cp.uint64)[None, :]
    first = (indices % 2)[:, None]
    expected = cp.full_like(dst, 255)
    expected[:chunks] = cp.where(
        (cols >= first) & (cols < first + sizes[:, None]), src[:chunks], 255
    )
    for _ in range(3):
        dst.fill(255)
        kernel((75,), (1024,), (src_addrs, dst_addrs, sizes, np.int32(chunks)))
        cp.testing.assert_array_equal(dst, expected)


def test_compact_copy_pack_unpack():
    """Exercise mixed-sized transfers in both directions, including chunk tails."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is required")

    repo = Path(__file__).resolve().parents[3]
    kernel_source = (
        repo / "megatron/core/resharding/nvshmem_copy_service/kernels/chunked_kernel.cu"
    ).read_text()
    kernel = cp.RawKernel(kernel_source, "compact_batched_copy_kernel", options=("-std=c++11",))
    chunk = 128 * 1024
    sizes = [9, chunk + 27, 2 * chunk + 16]
    starts = [1, 32, chunk + 128]
    src = (cp.arange(starts[-1] + sizes[-1], dtype=cp.int32) % 251).astype(cp.uint8)
    packed = cp.empty(sum(sizes), dtype=cp.uint8)
    restored = cp.full_like(src, 255)
    expected = cp.full_like(src, 255)
    for start, size in zip(starts, sizes):
        expected[start : start + size] = src[start : start + size]

    from megatron.core.resharding.nvshmem_copy_service.planning.copy_descriptors import (
        build_copy_descriptors,
    )

    def table(array):
        rows, count = build_copy_descriptors(
            [array.data.ptr] * len(starts), starts, sizes, packed.nbytes
        )
        return cp.asarray(rows, dtype=cp.uint64), count

    src_table, chunk_count = table(src)
    dst_table, _ = table(restored)
    for _ in range(3):
        restored.fill(255)
        for descriptors, pack in ((src_table, 1), (dst_table, 0)):
            kernel(
                (75,),
                (1024,),
                (descriptors, np.uint64(packed.data.ptr), np.int32(3),
                 np.int32(chunk_count), np.int32(pack)),
            )
        cp.testing.assert_array_equal(restored, expected)
