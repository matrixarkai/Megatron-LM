# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""
GPU execution planning for pack/unpack operations.

Converts high-level task descriptions into GPU-ready metadata
(pointer arrays, sizes, chunking) for kernel execution.
"""

from typing import Dict, List, Optional, Tuple

try:
    import cupy as cp

    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False

import torch

from ..logger import PELogger
from ..memory.tensor_pointer_utils import TensorPointerExtractor
from ..nvshmem_types import ReceiveRequest, ScheduledBatch
from .copy_descriptors import build_copy_descriptors


class GPUExecutionPlanner:
    """Plans GPU kernel execution by building pointer arrays and metadata."""

    def __init__(self):
        self.tensor_utils = TensorPointerExtractor()

    def create_gpu_plans(
        self,
        iter_schedules: List[Dict[str, Optional[ScheduledBatch]]],
        send_slots: List,
        recv_slots: List,
        receive_requests: List[ReceiveRequest],
    ) -> None:
        """
        Build GPU execution plans for all iterations.

        Modifies iter_schedules in-place by adding gpu_plan to each batch.

        Args:
            iter_schedules: List of iteration schedules (dicts with 'send' and 'recv')
            send_slots: List of send buffer slots
            recv_slots: List of receive buffer slots
            receive_requests: List of all receive requests for matching
        """
        if not HAVE_CUPY:
            raise RuntimeError(
                "cupy is not available. Please install cupy to use GPUExecutionPlanner."
            )

        PELogger.debug(f"Creating GPU plans for {len(iter_schedules)} iterations")
        for i, sched in enumerate(iter_schedules):
            send_batch = sched["send"]
            if send_batch:
                # Build Pack Metadata
                ptrs: List[int] = []
                positions: List[int] = []
                sizes: List[int] = []

                for t in send_batch.tasks:
                    # Extract pointer from tensor
                    ptr = self.tensor_utils.get_pointer(t.src_tensor)
                    ptrs.append(ptr)
                    positions.append(t.src_pos)
                    sizes.append(t.size)

                # Plan kernel args for packing
                send_batch.gpu_plan = self._plan_kernel_args(
                    ptrs, positions, sizes, is_pack=True, slot=send_slots[i % 2]
                )
                task_ids = [t.task_id for t in send_batch.tasks]
                PELogger.debug(
                    f"  Iter {i} send plan: {len(send_batch.tasks)} tasks → "
                    f"PE {send_batch.dest_pe}, {send_batch.total_size} bytes"
                )
                displayed_ids = task_ids[:10] if len(task_ids) <= 10 else task_ids[:10] + ["..."]
                PELogger.debug(f"    Send task IDs: {displayed_ids}")

            recv_batch = sched["recv"]
            if recv_batch:
                # Build Unpack Metadata
                summary = recv_batch.tasks_summary

                # Skip if no summary available (shouldn't happen in normal operation)
                if summary is None:
                    PELogger.error(
                        f"Iter {i}: recv batch from PE {recv_batch.src_pe} has no "
                        "tasks_summary - UNPACK WILL BE SKIPPED!"
                    )
                    recv_batch.gpu_plan = None
                    continue

                PELogger.debug(
                    f"  Iter {i} recv from PE {recv_batch.src_pe}: "
                    f"{len(summary.task_ids)} tasks in summary"
                )

                ptrs = []
                positions = []
                sizes = []

                # Create fast lookup map for receive requests
                relevant_reqs: Dict[int, ReceiveRequest] = {
                    r.task_id: r for r in receive_requests if r.src_pe == recv_batch.src_pe
                }

                # Match summary tasks with receive requests
                matched_task_ids: List[int] = []
                unmatched_task_ids: List[int] = []
                for t_id, t_size in zip(summary.task_ids, summary.task_sizes):
                    if t_id in relevant_reqs:
                        req = relevant_reqs[t_id]
                        ptr = self.tensor_utils.get_pointer(req.dest_tensor)
                        ptrs.append(ptr)
                        positions.append(req.dest_pos)
                        sizes.append(t_size)  # Use sender's size
                        matched_task_ids.append(t_id)
                    else:
                        unmatched_task_ids.append(t_id)
                        PELogger.error(
                            f"Iter {i}: Unexpected task {t_id} from PE "
                            f"{recv_batch.src_pe} - no matching recv request!"
                        )

                if unmatched_task_ids:
                    PELogger.error(
                        f"  Iter {i}: {len(unmatched_task_ids)} unmatched tasks "
                        f"from PE {recv_batch.src_pe}: {unmatched_task_ids[:10]}"
                    )

                # Plan kernel args for unpacking
                recv_batch.gpu_plan = self._plan_kernel_args(
                    ptrs, positions, sizes, is_pack=False, slot=recv_slots[i % 2]
                )

                if recv_batch.gpu_plan is None:
                    PELogger.error(
                        f"  Iter {i} recv plan: FAILED - no gpu_plan created for "
                        f"{len(sizes)} tasks from PE {recv_batch.src_pe}"
                    )
                else:
                    PELogger.debug(
                        f"  Iter {i} recv plan: {len(sizes)} tasks ← "
                        f"PE {recv_batch.src_pe}, {recv_batch.total_size} bytes"
                    )
                    displayed_recv_ids = (
                        matched_task_ids[:10]
                        if len(matched_task_ids) <= 10
                        else matched_task_ids[:10] + ["..."]
                    )
                    PELogger.debug(f"    Recv task IDs: {displayed_recv_ids}")

    def _plan_kernel_args(
        self,
        ptrs: List[int],
        positions: List[int],
        sizes: List[int],
        is_pack: bool,
        slot: torch.Tensor,
    ) -> Optional[Tuple[object, int, int, int, bool]]:
        """Upload one descriptor per nonempty transfer."""
        descriptors, chunks = build_copy_descriptors(ptrs, positions, sizes, slot.nbytes)
        if not descriptors:
            return None
        table = torch.tensor(descriptors, dtype=torch.int64, device=slot.device)
        with cp.cuda.Device(slot.device.index):
            return (cp.asarray(table), slot.data_ptr(), len(descriptors), chunks, is_pack)
