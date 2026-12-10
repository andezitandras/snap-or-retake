"""The networks: lab 4's SmallCNN, pretrained ResNet18 and ConvNeXt-Tiny, timm's ConvNeXts, how the config builds them, and how a checkpoint gives one back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet18_Weights, convnext_tiny, resnet18


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class PooledRegressor(nn.Module):
    """What every network here shares: standardised grey input, a feature map, mean and max pooling, one logit.

    A subclass builds `self.features` (grey (B, 1, H, W) in, (B, width, h, w)
    out), then calls `_add_head` and, after any initialisation of its own,
    `_init_head`; that order keeps SmallCNN's random draws exactly those of the
    reference. The pooling concatenates the mean over all positions ("how
    sharp is the page overall") with the maximum ("how strong is the strongest
    response anywhere").

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    features: nn.Module

    def _add_head(self, width: int, dropout: float) -> None:
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

    def _init_head(self, prior: float) -> None:
        # The head starts with tiny weights and its bias at logit(prior), so
        # that step 0 predicts the training mean instead of 0.5.
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class SmallCNN(PooledRegressor):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self._add_head(widths[-1], dropout)
        # He initialisation for the ReLU stack (lecture 4).
        for m in self.features.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        self._init_head(prior)


class ResNetRegressor(PooledRegressor):
    """torchvision's ResNet18, ImageNet weights, reading one grey channel.

    The first convolution's three colour filters are summed into one grey
    filter: a grey page fed to all three channels would give exactly the same
    response, so the pretrained features keep their meaning. Overall stride 32,
    so a 768 px page becomes a 24 x 24 map of 512 channels.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(net.conv1.weight.sum(1, keepdim=True))
        self.features = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool,
                                      net.layer1, net.layer2, net.layer3, net.layer4)
        self._add_head(512, dropout)
        self._init_head(prior)


class ConvNeXtRegressor(PooledRegressor):
    """torchvision's ConvNeXt-Tiny, ImageNet weights, reading one grey channel.

    Its normalisation is LayerNorm, which works on each photograph on its
    own: unlike BatchNorm it behaves the same with a batch of 4 as with 64, so
    a large network can train in the small batches a 4 GB GPU allows. The stem
    (a 4 x 4 stride-4 patch convolution) gets its colour filters summed into
    one grey filter, as in ResNetRegressor. The pretrained final LayerNorm is
    kept, applied at every position, so the map the pooling sees has the
    scale the network was trained to produce. Overall stride 32: a 768 px
    page becomes a 24 x 24 map of 768 channels.
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, prior: float = 0.5,
                 drop_path: float = 0.1):
        super().__init__()
        # drop_path: stochastic depth, the chance (rising to this value in the
        # last block) that a residual block is skipped for a photograph during
        # training; 0.1 is torchvision's default. A regulariser: no single path
        # through the network can carry the prediction alone.
        net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None,
                            stochastic_depth_prob=drop_path)
        rgb = net.features[0][0]
        stem = nn.Conv2d(1, rgb.out_channels, rgb.kernel_size, stride=rgb.stride, padding=rgb.padding)
        with torch.no_grad():
            stem.weight.copy_(rgb.weight.sum(1, keepdim=True))
            stem.bias.copy_(rgb.bias)
        net.features[0][0] = stem
        self.features = nn.Sequential(net.features, net.classifier[0])
        self._add_head(768, dropout)
        self._init_head(prior)


class TimmRegressor(PooledRegressor):
    """A ConvNeXt (V1 or V2) from timm with its pretrained weights, reading one grey channel.

    timm holds weights torchvision does not have, such as ConvNeXt V2's:
    self-supervised masked-image pretraining (FCMAE), then ImageNet-22k, then
    ImageNet-1k at 384 px. `name` is timm's model name and `weights` its
    pretrained tag, e.g. convnextv2_base and fcmae_ft_in22k_in1k_384. With
    in_chans=1 timm sums the stem's colour filters into one grey filter, as
    ConvNeXtRegressor does. The final LayerNorm (timm keeps it in the head) is
    applied at every position before the pooling, also as in ConvNeXtRegressor.
    """

    def __init__(self, name: str, weights: str, pretrained: bool = True, dropout: float = 0.0,
                 prior: float = 0.5, drop_path: float = 0.1):
        super().__init__()
        import timm   # only the configs that name a timm model need it

        net = timm.create_model(f"{name}.{weights}", pretrained=pretrained, in_chans=1,
                                num_classes=0, drop_path_rate=drop_path)
        self.features = nn.Sequential(net.stem, net.stages, net.norm_pre, net.head.norm)
        self._add_head(net.num_features, dropout)
        self._init_head(prior)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool | None = None) -> PooledRegressor:
    """The network the config names (`model.arch`, default smallcnn; with `model.source: timm`, timm's
    model of that name with the pretrained tag `model.weights`).

    `pretrained` overrides `model.pretrained`; load_checkpoint passes False,
    since the checkpoint's own weights replace the downloaded ones anyway.
    """
    m = cfg["model"]
    arch = m.get("arch", "smallcnn")
    if arch == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    if pretrained is None:
        pretrained = m.get("pretrained", False)
    if m.get("source") == "timm":
        return TimmRegressor(arch, m["weights"], pretrained, m["dropout"], prior, m.get("drop_path", 0.1))
    if arch == "resnet18":
        return ResNetRegressor(pretrained, m["dropout"], prior)
    if arch == "convnext_tiny":
        return ConvNeXtRegressor(pretrained, m["dropout"], prior, m.get("drop_path", 0.1))
    raise ValueError(f"unknown model.arch {arch!r}")


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
