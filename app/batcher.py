"""Hand-rolled asyncio dynamic batching queue.

This is the core of the inference server. It collects individual HTTP requests
into batches using an asyncio.Queue and a timeout window, then runs batched
inference on the GPU/CPU in a thread pool to keep the event loop non-blocking.

Architecture:
    1. Each /predict request calls enqueue(), which creates an asyncio.Future
       and puts it on the queue, then awaits the future.
    2. A background coroutine (batching_worker) drains the queue:
       - Blocks until the first request arrives
       - Accumulates more requests for up to MAX_WAIT_SECONDS
         (default 50ms, env MAX_WAIT_MS)
       - Caps the batch at MAX_BATCH_SIZE (default 32, env MAX_BATCH_SIZE)
       - Offloads inference to a thread via run_in_executor
       - Resolves all futures with their results

No third-party batching libraries are used. Every line is explainable in an
interview.
"""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any

from app.model import predict_batch

logger = logging.getLogger(__name__)

# --- Configuration ---
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
MAX_WAIT_SECONDS = float(os.getenv("MAX_WAIT_MS", "50")) / 1000  # accumulation window
MAX_QUEUE_DEPTH = 500  # Overload protection threshold


@dataclass
class InferenceRequest:
    """A single inference request waiting in the batch queue."""

    text: str
    future: asyncio.Future = field(repr=False)


# --- Module-level singleton queue ---
_queue: asyncio.Queue | None = None


def get_queue() -> asyncio.Queue:
    """Get or create the global inference queue (singleton)."""
    global _queue
    if _queue is None:
        _queue = asyncio.Queue()
    return _queue


def get_queue_depth() -> int:
    """Return the current number of items waiting in the queue."""
    if _queue is None:
        return 0
    return _queue.qsize()


async def enqueue(text: str) -> dict[str, Any]:
    """Enqueue a text for batched inference.

    Called by each HTTP request handler. Creates an asyncio.Future, places it
    on the queue, and awaits the result. The caller suspends here until the
    batching_worker processes its batch and resolves the future.

    Args:
        text: Input text for sentiment analysis.

    Returns:
        Dict with 'result' (model output) and 'batch_size' keys.

    Raises:
        RuntimeError: If the queue depth exceeds MAX_QUEUE_DEPTH (overload).
    """
    queue = get_queue()

    # Overload protection: reject early if queue is too deep
    if queue.qsize() >= MAX_QUEUE_DEPTH:
        raise RuntimeError(
            f"Queue depth ({queue.qsize()}) exceeds limit ({MAX_QUEUE_DEPTH}). "
            "Server is overloaded."
        )

    loop = asyncio.get_running_loop()
    future = loop.create_future()
    await queue.put(InferenceRequest(text=text, future=future))
    return await future  # Suspends until batch is processed


async def batching_worker() -> None:
    """Background coroutine that drains the queue and runs batched inference.

    Lifecycle:
        1. Wait (block) until the first request arrives on the queue.
        2. Open an accumulation window of MAX_WAIT_SECONDS (default 50ms,
           env MAX_WAIT_MS) — pull as many additional requests as possible,
           up to MAX_BATCH_SIZE (default 32, env MAX_BATCH_SIZE).
        3. When the window closes OR the batch is full, run inference on all
           collected texts via run_in_executor (thread pool).
        4. Resolve each request's future with its individual result.
        5. Loop back to step 1.

    Error handling:
        If inference raises an exception, it is propagated to every future
        in the current batch, so each waiting HTTP handler gets a proper error.
    """
    global _queue
    # Fresh queue per worker start: an asyncio.Queue binds to the loop that first
    # uses it, so a stale one would break after a loop restart (tests, --reload)
    _queue = queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    logger.info(
        "Batching worker started (max_batch=%d, timeout=%.0fms, max_queue=%d)",
        MAX_BATCH_SIZE,
        MAX_WAIT_SECONDS * 1000,
        MAX_QUEUE_DEPTH,
    )

    while True:
        # Step 1: Block until the first request arrives
        first: InferenceRequest = await queue.get()
        batch: list[InferenceRequest] = [first]

        # Step 2: Accumulate more requests until the deadline closes
        deadline = loop.time() + MAX_WAIT_SECONDS
        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                item: InferenceRequest = await asyncio.wait_for(
                    queue.get(), timeout=remaining
                )
                batch.append(item)
            except asyncio.TimeoutError:
                break  # Deadline hit — process what we have

        # Step 3: Run batched inference in a thread (keeps event loop free)
        texts = [req.text for req in batch]
        try:
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(None, predict_batch, texts)

            # Step 4: Resolve each future with its individual result
            for req, result in zip(batch, results):
                if not req.future.done():
                    req.future.set_result(
                        {
                            "result": result,
                            "batch_size": len(batch),
                        }
                    )

            logger.debug("Processed batch of %d requests", len(batch))

        except Exception as e:
            # Propagate the error to all waiting handlers
            logger.error("Batch inference failed: %s", e)
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(e)
