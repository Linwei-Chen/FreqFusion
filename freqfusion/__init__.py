from .checkpoint import checkpoint_prefixes
from .ops import CARAFE, carafe

__all__ = ["CARAFE", "FreqFusion", "carafe", "checkpoint_prefixes"]


def __getattr__(name):
    # 旧模块负责定义模型，延迟导入以保留原来的模型类路径。
    if name == "FreqFusion":
        from FreqFusion import FreqFusion

        return FreqFusion
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
