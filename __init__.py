"""ComfyUI custom node entry point."""

from .comfy_node import TaoMateRefVSR

NODE_CLASS_MAPPINGS = {"TaoMateRefVSR": TaoMateRefVSR}
NODE_DISPLAY_NAME_MAPPINGS = {"TaoMateRefVSR": "TaoMate-RefVSR"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
