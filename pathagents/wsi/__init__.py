"""Native high-performance WSI reading, tissue segmentation, and multi-scale patching engine."""

from pathagents.wsi.patcher import IntegralGridPatcher, PatchCoordinates
from pathagents.wsi.reader import (
    WSI_READER_REGISTRY,
    BaseWSIReader,
    ImageFileWSIReader,
    OpenSlideWSIReader,
    PyVipsWSIReader,
    get_wsi_reader_cls,
    list_wsi_readers,
    open_wsi,
    register_wsi_reader,
)
from pathagents.wsi.segmenter import FastTissueSegmenter, TissueMask, TissueSegConfig

__all__ = [
    "WSI_READER_REGISTRY",
    "BaseWSIReader",
    "OpenSlideWSIReader",
    "PyVipsWSIReader",
    "ImageFileWSIReader",
    "register_wsi_reader",
    "get_wsi_reader_cls",
    "list_wsi_readers",
    "open_wsi",
    "TissueSegConfig",
    "TissueMask",
    "FastTissueSegmenter",
    "PatchCoordinates",
    "IntegralGridPatcher",
]
