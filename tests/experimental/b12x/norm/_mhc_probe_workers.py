"""One spawn cohort per live mHC probe. No CUDA or distributed dependencies."""

import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.connection import wait


def _rank(worker, rank, args, reports, barrier):
    def checkpoint(phase):
        # Only small, rank-independent config tuples and phase labels. A dead
        # rank can strand this host rendezvous, but never the parent watchdog.
        reports[rank].value = repr(phase).encode("ascii")
        barrier.wait()
        observed = [report.value for report in reports]
        if len(set(observed)) != 1:
            raise RuntimeError(f"mHC probe disagreement: {observed}")
        barrier.wait()  # finish reading before any rank overwrites its slot

    try:
        # Spawn imports the probe outside pytest's assertion rewriting.
        if not __debug__:
            raise RuntimeError("mHC probe workers require Python assertions")
        worker(rank, *args, checkpoint=checkpoint)
        checkpoint("finished")
        reports[rank].value = b"done"
    except BaseException:
        # Never run process finalizers or attempt local recovery while a peer
        # may still be spinning on our IPC allocation.
        try:
            traceback.print_exc()
        finally:
            os._exit(1)


def supervise(worker, world_size, args, *, timeout_s=300):
    """Bound startup, all rank work and shutdown with one deadline, not N joins."""
    deadline = time.monotonic() + timeout_s
    ctx = mp.get_context("spawn")
    reports = [ctx.RawArray("c", 256) for _ in range(world_size)]
    barrier = ctx.Barrier(world_size)
    children = []
    try:
        for rank in range(world_size):
            child = ctx.Process(target=_rank, args=(worker, rank, args, reports, barrier))
            children.append(child)
            child.start()
        pending = {child.sentinel: i for i, child in enumerate(children)}
        while pending:
            remaining = deadline - time.monotonic()
            ready = wait(pending, timeout=remaining) if remaining > 0 else ()
            if not ready:
                raise TimeoutError(f"mHC probe stalled: ranks {list(pending.values())}")
            for sentinel in ready:
                rank = pending.pop(sentinel)
                child = children[rank]
                child.join(timeout=max(0, deadline - time.monotonic()))
                if child.exitcode != 0 or reports[rank].value != b"done":
                    raise RuntimeError(
                        f"mHC probe rank {rank} exited {child.exitcode} "
                        f"without success: {reports[rank].value!r}"
                    )
    finally:
        # ProcessContext.join can itself join without a timeout on rank error.
        # Signal every remaining rank before waiting for any one of them.
        started = [child for child in children if child.pid is not None]
        for child in started:
            if child.is_alive():
                child.kill()
        reap_by = time.monotonic() + 5
        for child in started:
            child.join(timeout=max(0, reap_by - time.monotonic()))
        survivors = [child.pid for child in started if child.exitcode is None]
        if survivors:
            raise RuntimeError(f"mHC probe ranks not reaped: {survivors}")
