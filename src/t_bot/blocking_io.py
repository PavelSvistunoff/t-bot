import asyncio
from collections.abc import Callable


async def run_sync_operation[**P, T](
    operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Retain the coroutine's concurrency slot until blocking work actually stops."""
    task = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Running threads cannot be cancelled. Finish their bounded operation
        # before releasing a conversation, but never publish a cancelled result.
        completion = asyncio.gather(task, return_exceptions=True)
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError:
                # Shutdown may cancel a job already cancelled by its user.
                continue
        raise
