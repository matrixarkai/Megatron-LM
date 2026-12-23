# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Host representation of compact CUDA copy plans."""

from typing import List, Sequence, Tuple

# Must match COPY_CHUNK_BYTES in kernels/chunked_kernel.cu.
_CHUNK_BYTES = 128 * 1024
_MAX_CHUNKS = (1 << 31) - 1
_MAX_WORD = (1 << 63) - 1


def build_copy_descriptors(
    pointers: Sequence[int],
    positions: Sequence[int],
    sizes: Sequence[int],
    capacity: int,
) -> Tuple[List[Tuple[int, int, int, int]], int]:
    """Return (tensor address, packed offset, bytes, first chunk) records."""
    if len(pointers) != len(positions) or len(pointers) != len(sizes):
        raise ValueError("Copy plan metadata lengths differ")
    records = []
    packed_offset = chunks = 0
    for pointer, position, size in zip(pointers, positions, sizes):
        if position < 0 or size < 0:
            raise ValueError("Copy positions and sizes must be nonnegative")
        if size == 0:
            continue
        address = pointer + position
        if pointer <= 0 or address + size - 1 > _MAX_WORD:
            raise ValueError("Tensor address range cannot be represented in the copy plan")
        if packed_offset + size > min(capacity, _MAX_WORD):
            raise ValueError("Copy plan exceeds the packed buffer capacity")
        next_chunk = chunks + 1 + (size - 1) // _CHUNK_BYTES
        if next_chunk > _MAX_CHUNKS:
            raise ValueError("Copy plan exceeds the CUDA chunk count limit")
        records.append((address, packed_offset, size, chunks))
        chunks = next_chunk
        packed_offset += size
    return records, chunks
