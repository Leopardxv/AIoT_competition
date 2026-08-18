"""ELF2 dispatch engines with lazy imports."""

__all__ = ["LlamaEngine", "VisionNPU", "RKLLMEngine"]


def __getattr__(name):
    if name == "LlamaEngine":
        from .llama_engine import LlamaEngine
        return LlamaEngine
    if name == "VisionNPU":
        from .rknn_vision import VisionNPU
        return VisionNPU
    if name == "RKLLMEngine":
        from .rkllm_engine import RKLLMEngine
        return RKLLMEngine
    raise AttributeError(name)
