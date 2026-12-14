"""Non-invasive import shim for vLLM on Ampere GPUs (RTX 3090).

vLLM 0.16 probes `flash_attn.cute.interface` (FA4, Hopper/Blackwell only) inside a
`try ... except ImportError` block, which fails with AttributeError when an
incompatible `cutlass` package is installed. Blocking `flash_attn.cute` with
ImportError lets vLLM cleanly fall back to FA2 without modifying any conda env.
"""

import sys
from importlib.abc import MetaPathFinder


class _DisableFlashAttnCute(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "flash_attn.cute" or fullname.startswith("flash_attn.cute."):
            raise ImportError("Disabled flash_attn.cute (FA4) on Ampere GPU; using FA2.")
        return None


sys.meta_path.insert(0, _DisableFlashAttnCute())
