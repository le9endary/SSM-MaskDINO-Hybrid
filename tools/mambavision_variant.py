"""MambaVision backbone variant validation (T / Tiny only)."""

from __future__ import annotations

SUPPORTED_MAMBAVISION_VARIANTS = frozenset({"T", "TINY"})
DEFAULT_MAMBAVISION_VARIANT = "T"
MAMBAVISION_T_WEIGHTS_URL = (
    "https://huggingface.co/nvidia/MambaVision-T-1K/resolve/main/"
    "mambavision_tiny_1k.pth.tar"
)


def normalize_mambavision_variant(variant: str) -> str:
    """Return canonical variant name; only MambaVision-T (Tiny) is supported."""
    key = str(variant).strip().upper()
    if key in SUPPORTED_MAMBAVISION_VARIANTS:
        return DEFAULT_MAMBAVISION_VARIANT
    supported = ", ".join(sorted(SUPPORTED_MAMBAVISION_VARIANTS))
    raise ValueError(
        f"Unsupported MambaVision variant {variant!r}. "
        f"This release supports MambaVision-T only ({supported}). "
        "Other MambaVision sizes (S, B, L) use different channel widths and "
        "are not compatible with the published medical configs."
    )
