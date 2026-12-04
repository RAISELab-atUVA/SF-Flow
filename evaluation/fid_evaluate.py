"""Original ImageNet Inception-v3 features used by the paper's MMD and FID.

Inputs are grayscale or RGB tensors in [0, 1]. Preserve the historical bilinear
299-pixel resize and transform_input=False; no extra ImageNet normalization.
Use sf_flow.evaluate for the public evaluation command.
"""
from torch import nn
from torchvision import models


class InceptionFeatureExtractor(nn.Module):
    def __init__(self, model_type="inception_v3", checkpoint_path=None):
        super().__init__()
        if model_type != "inception_v3" or checkpoint_path is not None:
            raise ValueError("This release uses original ImageNet Inception-v3 only")
        self.model_type = model_type
        self.model = models.inception_v3(
            weights=models.Inception_V3_Weights.DEFAULT,
            aux_logits=True, transform_input=False)
        self.model.fc = nn.Identity()
        self.model.AuxLogits.fc = nn.Identity()
        self.model.eval().requires_grad_(False)

    def forward(self, x):
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        if x.shape[-2:] != (299, 299):
            x = nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.model(x)


def build_mmd_extractor(cache, checkpoint_path, factory=InceptionFeatureExtractor):
    if checkpoint_path is not None or cache.get("feature_extractor") is not None:
        raise ValueError("Use an original ImageNet Inception-v3 MMD cache")
    return factory()
