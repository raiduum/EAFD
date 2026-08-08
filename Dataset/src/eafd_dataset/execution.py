from __future__ import annotations

import multiprocessing
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


def resolve_worker_count(requested: int, item_count: int) -> int:
    if requested < 1:
        raise ValueError("workers must be >= 1")
    return max(1, min(int(requested), max(1, int(item_count))))


def ordered_bounded_process_map(
    worker: Callable[[InputT], OutputT],
    items: Sequence[InputT],
    *,
    workers: int,
    max_in_flight: int,
    start_method: str,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    max_tasks_per_child: int | None = None,
) -> Iterator[OutputT]:
    """Run concurrently while yielding exactly in input order with bounded IPC."""
    if max_in_flight < 1:
        raise ValueError("max_in_flight must be >= 1")
    if not items:
        return
    worker_count = resolve_worker_count(workers, len(items))
    if worker_count == 1:
        if initializer is not None:
            initializer(*initargs)
        for item in items:
            yield worker(item)
        return

    context = multiprocessing.get_context(start_method)
    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=context,
        initializer=initializer,
        initargs=initargs,
        max_tasks_per_child=max_tasks_per_child,
    )
    futures: dict[Future[OutputT], int] = {}
    buffered: dict[int, OutputT] = {}
    submit_index = 0
    yield_index = 0
    limit = int(max_in_flight)

    def submit_until_full() -> None:
        nonlocal submit_index
        while (
            submit_index < len(items)
            and len(futures) + len(buffered) < limit
        ):
            future = executor.submit(worker, items[submit_index])
            futures[future] = submit_index
            submit_index += 1

    try:
        submit_until_full()
        while submit_index < len(items) or futures or buffered:
            while yield_index in buffered:
                result = buffered.pop(yield_index)
                yield_index += 1
                submit_until_full()
                yield result

            if not futures:
                submit_until_full()
                if not futures:
                    if yield_index != len(items):
                        raise RuntimeError(
                            "Ordered process map stopped before every item was yielded"
                        )
                    break

            completed, _ = wait(tuple(futures), return_when=FIRST_COMPLETED)
            for future in completed:
                position = futures.pop(future)
                buffered[position] = future.result()

        if yield_index != len(items):
            raise RuntimeError("Ordered process map did not yield every input item")
    except BaseException:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
