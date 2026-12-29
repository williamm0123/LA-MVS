"""Lower the memory peak of many-view inference without changing a single operation.

models/sva.py SVAPathway.forward keeps the plain FPN features of every view alive until it returns
and adds them out of place. At 1920x1080 that is the peak of the whole network (3.9 GiB per view,
~80 GiB for 20 views). The version below runs the same calls on the same tensors, but adds in place
and drops each FPN level once it is used, so the depth is bit-identical. Inference only.
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F


def release_features(model) -> None:
    """Patch ``model.sva_pathway`` of this instance."""
    path = model.sva_pathway
    if path is None or model.training:
        raise RuntimeError("release_features: needs an eval-mode model with the SVA pathway")

    def forward(self, feats):
        prev = self.fmt(feats.pop(self.strides[0]))
        out = {self.strides[0]: prev}
        for stride, red, sm in zip(self.strides[1:], self.reduce, self.smooth):
            f = feats.pop(stride)
            shape = f.shape
            x = F.interpolate(red(prev.flatten(0, 1)), size=shape[-2:], mode="bilinear", align_corners=False)
            g = f.flatten(0, 1)
            if x.dtype == torch.result_type(x, g):             # same dtype as x + g
                x += g
            else:
                x = x + g
            del f, g
            prev = out[stride] = sm(x).view(shape)
            del x
        return out

    path.forward = types.MethodType(forward, path)
