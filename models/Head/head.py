import torch.nn as nn
from .registry import build_head, list_heads, head_names, resolve_head  # noqa: F401


def make_head(opt):
    return Head(opt)


class Head(nn.Module):
    """Thin wrapper kept from the original repo.

    The selected head lives in ``self.head`` exactly as before, so every checkpoint key
    (``head.head.<...>``) is unchanged.  The if/elif chain of the original file is replaced
    by the Head Registry (models/Head/registry.py); each class is still built as ``Cls(opt)``.
    """

    def __init__(self, opt) -> None:
        super().__init__()
        self.head = self.init_head(opt)
        self.opt = opt

    def init_head(self, opt):
        return build_head(opt)

    def forward(self, features):
        features = self.head(features)
        return features
