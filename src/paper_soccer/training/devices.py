"""Lazy device selection for CPU and neural RL agents."""

DEVICE_CHOICES = ("cpu", "cuda", "mps", "auto")


def resolve_device(
    requested: str,
    *,
    allow_cuda: bool = False,
    allow_mps: bool = False,
) -> str:
    """Resolve the actual device without importing torch unnecessarily."""

    if requested not in DEVICE_CHOICES:
        raise ValueError(f"Unknown device: {requested}")

    if requested == "cpu":
        return "cpu"

    if requested == "cuda" and not allow_cuda:
        raise ValueError("Agent does not support CUDA")

    if requested == "mps" and not allow_mps:
        raise ValueError("Agent does not support MPS")

    if requested == "auto" and not (allow_cuda or allow_mps):
        return "cpu"

    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise

        raise RuntimeError(
            "PyTorch is required for accelerator execution"
        ) from exc

    if requested in ("cuda", "auto") and allow_cuda:

        if torch.cuda.is_available():
            return "cuda"

        if requested == "cuda":
            raise RuntimeError("CUDA is not available")

    if requested in ("mps", "auto") and allow_mps:

        mps = getattr(torch.backends, "mps", None)

        if mps is not None and mps.is_available():
            return "mps"

        if requested == "mps":
            raise RuntimeError("MPS is not available")

    return "cpu"