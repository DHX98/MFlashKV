"""Python bindings for Ascend 950DT/950PR MFlashKV UDMA engine and POSIX SHM index."""

from mflashkv_ascend._ext import (
    MFlashKVEngine,
    ShmMetaClient,
    auto_detect_npu_eid,
    calc_num_blocks,
)

__all__ = [
    "MFlashKVEngine",
    "ShmMetaClient",
    "auto_detect_npu_eid",
    "calc_num_blocks",
]
