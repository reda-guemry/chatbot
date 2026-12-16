from __future__ import annotations

import gc


def free_memory() -> None:
    """Best-effort memory cleanup for local notebook/script runs."""
    gc.collect()
    try:
        import torch
    except Exception:
        return

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # ipc_collect is CUDA-only and may not exist on some builds
        ipc_collect = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc_collect):
            ipc_collect()
