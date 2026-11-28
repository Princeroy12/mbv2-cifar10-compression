"""
Q2: A hand-written compression pipeline for MobileNet-v2. No torch.quantization or other
compression API is used; everything is built from basic tensor operations.

Pipeline
--------
1. fold_bn()          Fold every BatchNorm into the preceding conv (W' = W*g/sigma, b' = ...).
                      This is what a deployed model stores; it removes the BN tensors entirely.
2. quantize_model()   Replace every Conv2d / Linear with QConv2d / QLinear:
                        * weights: symmetric, per-output-channel, b-bit integers;
                          clipping range picked per channel to minimise the MSE.
                        * activations: asymmetric (scale + zero-point), per-tensor, b-bit,
                          range calibrated from percentiles on training images.
                      The bit-widths are configurable per layer type (first/last, depthwise, rest).
3. calibrate()        Run a few batches to fix the activation ranges.
4. qat_finetune()     (Optional) Quantization-aware fine-tuning using the straight-through
                      estimator (STE), which recovers accuracy at low bit-widths.
5. convert_to_packed() Store the integer weights BIT-PACKED in uint8 buffers (e.g. two 4-bit
                      weights per byte). This is what actually sits in RAM/VRAM; the weights are
                      unpacked and dequantized on the fly, layer by layer, in forward().
6. memory_report() / activation_report()
                      Count the real bytes of every tensor held by the model (packed weights,
                      per-channel scales, biases, activation scale/zero-points), plus the
                      activation memory at the chosen activation bit-width.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import InvertedResidual


# --------------------------------------------------------------------------------------
# 1. BatchNorm folding
# --------------------------------------------------------------------------------------
@torch.no_grad()
def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    inv_std = torch.rsqrt(bn.running_var + bn.eps)
    gamma = bn.weight * inv_std                                         # per output channel
    folded = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                       conv.padding, conv.dilation, conv.groups, bias=True).to(conv.weight.device)
    folded.weight.copy_(conv.weight * gamma.view(-1, 1, 1, 1))
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    folded.bias.copy_(bn.bias + (b - bn.running_mean) * gamma)
    return folded


def fold_bn(model: nn.Module) -> nn.Module:
    """Return a copy of `model` with every (Conv2d, BatchNorm2d) pair inside a Sequential folded."""
    model = copy.deepcopy(model).eval()

    def _recurse(module):
        for child in module.children():
            _recurse(child)
        if isinstance(module, nn.Sequential):
            names = list(module._modules.keys())
            for i in range(len(names) - 1):
                a, b = module._modules[names[i]], module._modules[names[i + 1]]
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                    module._modules[names[i]] = _fold_conv_bn(a, b)
                    module._modules[names[i + 1]] = nn.Identity()

    _recurse(model)
    return model


# --------------------------------------------------------------------------------------
# 2a. Weight quantization (symmetric, per-channel)
# --------------------------------------------------------------------------------------
def _qmax_signed(bits):
    return 2 ** (bits - 1) - 1          # restricted range: [-qmax, qmax], e.g. [-7, 7] for 4 bit


def _flatten_channels(w, per_channel):
    return w.flatten(1) if per_channel else w.flatten().unsqueeze(0)


def weight_scale(w, bits, per_channel, clip_ratio):
    """scale = clip_ratio * max|w| / qmax, one value per output channel (or one per tensor)."""
    maxabs = _flatten_channels(w, per_channel).abs().amax(1).clamp_min(1e-8)
    return clip_ratio * maxabs / _qmax_signed(bits)


def _bcast(scale, w):
    """Reshape a (C,) or (1,) scale so it broadcasts against weight w."""
    return scale.view(-1, *([1] * (w.ndim - 1)))


def quantize_weight_int(w, scale, bits):
    qmax = _qmax_signed(bits)
    return torch.clamp(torch.round(w / _bcast(scale, w)), -qmax, qmax)


@torch.no_grad()
def mse_clip_ratio(w, bits, per_channel, grid=None):
    """For each channel, search a clipping ratio r in (0.3, 1] that minimises ||Q(w) - w||^2.
    At low bit-widths clipping a few outliers gives a much finer step for all other weights."""
    if grid is None:
        grid = torch.linspace(1.0, 0.3, 71)
    qmax = _qmax_signed(bits)
    w2 = _flatten_channels(w.float(), per_channel)
    maxabs = w2.abs().amax(1, keepdim=True).clamp_min(1e-8)
    best_err = torch.full((w2.shape[0],), float("inf"), device=w.device)
    best_r = torch.ones(w2.shape[0], device=w.device)
    for r in grid.tolist():
        s = r * maxabs / qmax
        err = ((torch.clamp(torch.round(w2 / s), -qmax, qmax) * s - w2) ** 2).mean(1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_r = torch.where(better, torch.full_like(best_r, r), best_r)
    return best_r


# --------------------------------------------------------------------------------------
# 2b. Activation quantization (asymmetric, per-tensor, calibrated)
# --------------------------------------------------------------------------------------
class ActQuantizer(nn.Module):
    """Fake-quantizes a tensor to `bits` unsigned levels with a scale and zero-point.

    mode = "off"   : pass-through
           "calib" : record the percentile range of the incoming tensors
           "quant" : quantize -> dequantize (straight-through estimator for gradients)
    """

    def __init__(self, bits=8, percentile=99.99):
        super().__init__()
        self.bits = bits
        self.percentile = percentile
        self.mode = "off"
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("zero_point", torch.tensor(0.0))
        self._lo, self._hi = [], []

    @property
    def enabled(self):
        return self.bits < 32

    @torch.no_grad()
    def _observe(self, x):
        xs = x.detach().float().flatten()
        if xs.numel() > 2 ** 20:                       # subsample (torch.quantile size limit)
            xs = xs[torch.randint(xs.numel(), (2 ** 20,), device=xs.device)]
        p = self.percentile / 100.0
        self._lo.append(torch.quantile(xs, 1.0 - p).item())
        self._hi.append(torch.quantile(xs, p).item())

    @torch.no_grad()
    def finalize(self):
        lo = min(sum(self._lo) / len(self._lo), 0.0)   # make sure 0 is exactly representable
        hi = max(sum(self._hi) / len(self._hi), 0.0)
        hi = max(hi, lo + 1e-6)
        qmax = 2 ** self.bits - 1
        scale = (hi - lo) / qmax
        self.scale.fill_(scale)
        self.zero_point.fill_(round(-lo / scale))
        self._lo, self._hi = [], []

    def forward(self, x):
        if not self.enabled or self.mode == "off":
            return x
        if self.mode == "calib":
            self._observe(x)
            return x
        qmax = 2 ** self.bits - 1
        q = torch.clamp(torch.round(x / self.scale) + self.zero_point, 0, qmax)
        x_hat = (q - self.zero_point) * self.scale
        return x + (x_hat - x).detach()                # STE

    def extra_repr(self):
        return f"bits={self.bits}, mode={self.mode}"


# --------------------------------------------------------------------------------------
# 2c. Quantized layers (fake-quant; used for calibration, QAT and accuracy evaluation)
# --------------------------------------------------------------------------------------
class _QLayer(nn.Module):
    def __init__(self, layer, w_bits, a_bits, per_channel=True, w_clip="mse", act_percentile=99.99):
        super().__init__()
        self.w_bits, self.per_channel = w_bits, per_channel
        self.weight = nn.Parameter(layer.weight.detach().clone())
        self.bias = nn.Parameter(layer.bias.detach().clone()) if layer.bias is not None else None
        if w_bits < 32 and w_clip == "mse":
            ratio = mse_clip_ratio(self.weight.data, w_bits, per_channel)
        else:
            ratio = torch.ones(self.weight.shape[0] if per_channel else 1, device=self.weight.device)
        self.register_buffer("clip_ratio", ratio)
        self.act = ActQuantizer(a_bits, act_percentile)

    def qweight(self):
        w = self.weight
        if self.w_bits >= 32:
            return w
        s = weight_scale(w.detach(), self.w_bits, self.per_channel, self.clip_ratio)
        w_hat = quantize_weight_int(w, s, self.w_bits) * _bcast(s, w)
        return w + (w_hat - w).detach()                # STE

    def forward(self, x):
        return self._op(self.act(x), self.qweight(), self.bias)


class QConv2d(_QLayer):
    def __init__(self, conv: nn.Conv2d, *a, **kw):
        super().__init__(conv, *a, **kw)
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups

    def _op(self, x, w, b):
        return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, groups={self.groups}, w_bits={self.w_bits}"


class QLinear(_QLayer):
    def _op(self, x, w, b):
        return F.linear(x, w, b)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, w_bits={self.w_bits}"


def _set_module(root, name, new):
    parent = root
    *path, last = name.split(".")
    for p in path:
        parent = getattr(parent, p)
    setattr(parent, last, new)


def layer_kind(name, module, first_name, last_name):
    if name == first_name:
        return "first"
    if name == last_name:
        return "last"
    if isinstance(module, nn.Conv2d) and module.groups > 1 and module.groups == module.in_channels:
        return "depthwise"
    return "pointwise" if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1) else "other"


def quantize_model(model_folded, w_bits=8, a_bits=8, first_last_bits=8, dw_bits=None,
                   per_channel=True, w_clip="mse", act_percentile=99.99):
    """Replace Conv2d/Linear layers of a BN-folded model with quantized versions.

    first_last_bits : bit-width (weights AND input activation) of the stem conv and classifier
    dw_bits         : weight bit-width of depthwise convs (default: same as w_bits)
    """
    model = copy.deepcopy(model_folded)
    dw_bits = w_bits if dw_bits is None else dw_bits
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    first_name, last_name = layers[0][0], layers[-1][0]

    plan = []
    for name, m in layers:
        kind = layer_kind(name, m, first_name, last_name)
        wb = {"first": first_last_bits, "last": first_last_bits, "depthwise": dw_bits}.get(kind, w_bits)
        ab = first_last_bits if kind in ("first", "last") else a_bits
        cls = QConv2d if isinstance(m, nn.Conv2d) else QLinear
        _set_module(model, name, cls(m, wb, ab, per_channel, w_clip, act_percentile))
        plan.append({"layer": name, "kind": kind, "shape": list(m.weight.shape), "w_bits": wb, "a_bits": ab})

    # Residual blocks: quantize the block input once (shared by skip + conv path).
    for m in list(model.modules()):
        if isinstance(m, InvertedResidual) and m.use_res_connect:
            first_q = next(x for x in m.conv.modules() if isinstance(x, QConv2d))
            m.in_quant = first_q.act               # move the quantizer to the block input
            first_q.act = ActQuantizer(32)         # conv now receives the already-quantized tensor
    return model, plan


def act_quantizers(model):
    return [m for m in model.modules() if isinstance(m, ActQuantizer) and m.enabled]


@torch.no_grad()
def calibrate(model, loader, device, n_batches=20):
    model.eval()
    for q in act_quantizers(model):
        q.mode = "calib"
    for i, (x, _) in enumerate(loader):
        if i >= n_batches:
            break
        model(x.to(device))
    for q in act_quantizers(model):
        q.finalize()
        q.mode = "quant"


def qat_finetune(model, train_loader, device, epochs=2, lr=0.005, weight_decay=5e-5, log=print):
    """Quantization-aware fine-tuning: forward uses quantized weights/activations, backward uses
    the straight-through estimator, so the fp32 'shadow' weights adapt to the quantization grid."""
    if epochs <= 0:
        return model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
    for ep in range(epochs):
        model.train()
        tot, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            tot += y.size(0)
        log(f"  QAT epoch {ep + 1}/{epochs}: loss {loss_sum / tot:.4f}  train acc {100 * correct / tot:.2f}")
    model.eval()
    return model


# --------------------------------------------------------------------------------------
# 5. Bit-packing and the packed (deployable) model
# --------------------------------------------------------------------------------------
def pack_bits(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integers (< 2**bits) densely into a uint8 tensor (LSB first)."""
    v = u.flatten().to(torch.int32)
    shifts = torch.arange(bits, device=v.device, dtype=torch.int32)
    bitstream = ((v.unsqueeze(1) >> shifts) & 1).flatten().to(torch.uint8)
    pad = (-bitstream.numel()) % 8
    if pad:
        bitstream = torch.cat([bitstream, bitstream.new_zeros(pad)])
    weights = (2 ** torch.arange(8, device=v.device, dtype=torch.int32))
    return (bitstream.view(-1, 8).to(torch.int32) * weights).sum(1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device, dtype=torch.int32)
    bitstream = ((packed.to(torch.int32).unsqueeze(1) >> shifts) & 1).flatten()[: numel * bits]
    weights = (2 ** torch.arange(bits, device=packed.device, dtype=torch.int32))
    return (bitstream.view(numel, bits) * weights).sum(1)


class PackedLayer(nn.Module):
    """Holds only: bit-packed uint8 weights + fp32 per-channel scales + fp32 bias + act qparams."""

    def __init__(self, q: _QLayer):
        super().__init__()
        self.is_conv = isinstance(q, QConv2d)
        if self.is_conv:
            self.stride, self.padding, self.dilation, self.groups = q.stride, q.padding, q.dilation, q.groups
        w = q.weight.detach()
        self.bits, self.shape, self.numel = q.w_bits, tuple(w.shape), w.numel()
        if self.bits >= 32:
            self.register_buffer("weight_fp32", w.clone())
        else:
            s = weight_scale(w, self.bits, q.per_channel, q.clip_ratio)
            self.offset = _qmax_signed(self.bits)
            u = (quantize_weight_int(w, s, self.bits) + self.offset).to(torch.uint8)
            self.register_buffer("packed", pack_bits(u, self.bits))
            self.register_buffer("scale", s.float().clone())
        self.register_buffer("bias", q.bias.detach().clone() if q.bias is not None else None)
        self.act = copy.deepcopy(q.act)

    def dequant_weight(self):
        if self.bits >= 32:
            return self.weight_fp32
        u = unpack_bits(self.packed, self.bits, self.numel).view(self.shape).float()
        return (u - self.offset) * _bcast(self.scale, u)

    def forward(self, x):
        x = self.act(x)
        w = self.dequant_weight()                      # unpacked only for this layer, then freed
        if self.is_conv:
            return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return F.linear(x, w, self.bias)


def convert_to_packed(qmodel):
    model = copy.deepcopy(qmodel).eval()
    names = [n for n, m in model.named_modules() if isinstance(m, _QLayer)]
    for n in names:
        _set_module(model, n, PackedLayer(model.get_submodule(n)))
    return model


@torch.no_grad()
def check_packing_roundtrip(device="cpu"):
    """Sanity test: pack -> unpack must be lossless for every bit-width."""
    for bits in range(2, 9):
        u = torch.randint(0, 2 ** bits, (1001,), device=device)
        assert torch.equal(unpack_bits(pack_bits(u, bits), bits, u.numel()).to(u.dtype), u), bits
    return True


# --------------------------------------------------------------------------------------
# 6. Memory accounting
# --------------------------------------------------------------------------------------
def _nbytes(t):
    return t.numel() * t.element_size()


def fp32_baseline_bytes(model_fp32):
    """Bytes of the uncompressed fp32 model in memory: all parameters + BN running stats
    (num_batches_tracked, a training-only counter, is excluded)."""
    total, weights = 0, 0
    for name, t in list(model_fp32.named_parameters()) + list(model_fp32.named_buffers()):
        if name.endswith("num_batches_tracked"):
            continue
        total += t.numel() * 4
    for m in model_fp32.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            weights += m.weight.numel() * 4
    return {"total": total, "weights": weights}


def memory_report(packed_model):
    """Exact in-memory bytes of the packed model, split into categories."""
    r = {"weights_packed": 0, "weights_fp32_unquantized": 0, "weight_scales": 0,
         "bias": 0, "act_qparams": 0, "other": 0}
    for name, t in packed_model.named_buffers():
        leaf = name.split(".")[-1]
        if leaf == "packed":
            r["weights_packed"] += _nbytes(t)
        elif leaf == "weight_fp32":
            r["weights_fp32_unquantized"] += _nbytes(t)
        elif leaf == "scale" and ".act" not in name and not name.endswith("in_quant.scale"):
            r["weight_scales"] += _nbytes(t)
        elif leaf == "bias":
            r["bias"] += _nbytes(t)
        elif leaf in ("scale", "zero_point"):
            # activation quantizers, unless disabled (bits=32) -> those are dead buffers
            r["act_qparams"] += _nbytes(t)
        else:
            r["other"] += _nbytes(t)
    for _, p in packed_model.named_parameters():
        r["other"] += _nbytes(p)
    # Disabled quantizers (bits=32) carry two unused scalars; they would not exist in a real
    # deployment, so remove them from the count.
    dead = sum(_nbytes(m.scale) + _nbytes(m.zero_point) for m in packed_model.modules()
               if isinstance(m, ActQuantizer) and not m.enabled)
    r["act_qparams"] -= dead
    r["metadata_total"] = r["weight_scales"] + r["act_qparams"]
    r["total"] = sum(v for k, v in r.items() if k not in ("metadata_total",))
    return r


@torch.no_grad()
def activation_report(qmodel, device, input_shape=(1, 3, 32, 32)):
    """Activation memory for ONE image: every tensor that is stored/fed into a conv or linear
    layer is captured with a forward hook on its ActQuantizer. fp32 = 4 bytes/element;
    quantized = bits/8 bytes/element (bit-packed) + 8 bytes (scale, zero-point) per tensor."""
    records = []
    hooks = [q.register_forward_hook(
        lambda m, inp, out: records.append((inp[0].numel(), m.bits))) for q in act_quantizers(qmodel)]
    qmodel.eval()
    qmodel(torch.zeros(input_shape, device=device))
    for h in hooks:
        h.remove()
    fp32 = [n * 4 for n, _ in records]
    qnt = [math.ceil(n * b / 8) for n, b in records]
    return {
        "n_tensors": len(records),
        "fp32_total_bytes": sum(fp32),
        "quant_total_bytes": sum(qnt),
        "quant_total_bytes_with_qparams": sum(qnt) + 8 * len(records),
        "fp32_peak_tensor_bytes": max(fp32),
        "quant_peak_tensor_bytes": max(qnt),
    }
