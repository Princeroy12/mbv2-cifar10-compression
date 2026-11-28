"""
MobileNet-v2 adapted for CIFAR-10 (32x32 inputs).

Written from scratch, following the structure of torchvision's mobilenetv2.py
(https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py).

CIFAR changes compared to the ImageNet version:
  * The stem conv uses stride 1 instead of 2.
  * The second stage (t=6, c=24) uses stride 1 instead of 2.
  => The total downsampling is 8x (32 -> 4) instead of 32x, which keeps
     enough spatial resolution for 32x32 images.
"""
import torch
import torch.nn as nn


def _make_divisible(v, divisor=8, min_value=None):
    """Round the channel count to a multiple of `divisor` (same as torchvision)."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:  # do not round down by more than 10%
        new_v += divisor
    return new_v


class ConvBNReLU(nn.Sequential):
    """Conv2d -> BatchNorm2d -> ReLU6 (kept as a Sequential so BN folding is easy)."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, groups=1,
                 bn_momentum=0.1, bn_eps=1e-5):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch, eps=bn_eps, momentum=bn_momentum),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    """Expand (1x1) -> depthwise (3x3) -> project (1x1, linear bottleneck)."""

    def __init__(self, in_ch, out_ch, stride, expand_ratio, bn_momentum=0.1, bn_eps=1e-5):
        super().__init__()
        assert stride in (1, 2)
        hidden = int(round(in_ch * expand_ratio))
        self.use_res_connect = stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU(in_ch, hidden, kernel_size=1,
                                     bn_momentum=bn_momentum, bn_eps=bn_eps))
        layers += [
            ConvBNReLU(hidden, hidden, kernel_size=3, stride=stride, groups=hidden,
                       bn_momentum=bn_momentum, bn_eps=bn_eps),          # depthwise
            nn.Conv2d(hidden, out_ch, 1, 1, 0, bias=False),              # pointwise-linear
            nn.BatchNorm2d(out_ch, eps=bn_eps, momentum=bn_momentum),
        ]
        self.conv = nn.Sequential(*layers)
        # Placeholder used by the compression code: for residual blocks the block input is
        # quantized ONCE here, so the skip path and the conv path see the same stored tensor.
        self.in_quant = nn.Identity()

    def forward(self, x):
        x = self.in_quant(x)
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=10, width_mult=1.0, dropout=0.2,
                 bn_momentum=0.1, bn_eps=1e-5, round_nearest=8):
        super().__init__()
        input_channel = 32
        last_channel = 1280

        # t: expansion, c: output channels, n: repeats, s: stride of first block
        inverted_residual_setting = [
            [1, 16, 1, 1],
            [6, 24, 2, 1],   # CIFAR: stride 1 (ImageNet: 2)
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        input_channel = _make_divisible(input_channel * width_mult, round_nearest)
        self.last_channel = _make_divisible(last_channel * max(1.0, width_mult), round_nearest)

        features = [ConvBNReLU(3, input_channel, stride=1,  # CIFAR: stride 1 (ImageNet: 2)
                               bn_momentum=bn_momentum, bn_eps=bn_eps)]
        for t, c, n, s in inverted_residual_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, t,
                                                 bn_momentum=bn_momentum, bn_eps=bn_eps))
                input_channel = output_channel
        features.append(ConvBNReLU(input_channel, self.last_channel, kernel_size=1,
                                   bn_momentum=bn_momentum, bn_eps=bn_eps))
        self.features = nn.Sequential(*features)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.last_channel, num_classes),
        )

        # Weight init (same as torchvision)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def mobilenet_v2_cifar(num_classes=10, width_mult=1.0, dropout=0.2):
    return MobileNetV2(num_classes=num_classes, width_mult=width_mult, dropout=dropout)


if __name__ == "__main__":
    m = mobilenet_v2_cifar()
    n = sum(p.numel() for p in m.parameters())
    print(f"params: {n:,}  ({n * 4 / 2**20:.2f} MB fp32)")
    print(m(torch.randn(2, 3, 32, 32)).shape)
