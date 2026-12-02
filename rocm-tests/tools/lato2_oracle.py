"""Independent LATO.2 inference controls. No flex_gemm, Triton or spconv imports."""
from contextlib import contextmanager
from itertools import product

import numpy as np
import torch


def neighbour_rows(coords, size, dilation):
    """CPU coordinate lookup, one input row per dense-convolution tap. N denotes zero padding."""
    xyz = coords.detach().cpu().numpy().astype(np.int64)
    spans = xyz.max(0) - xyz.min(0) + 1
    radius = np.array(size) // 2 * dilation
    # Padding each axis prevents linearized keys from wrapping round an axis boundary.
    dims = spans[1:] + 2 * radius
    pitch = np.array([np.prod(dims), dims[1] * dims[2], dims[2], 1])
    keys = (xyz - xyz.min(0)) @ pitch + radius @ pitch[1:]
    order = keys.argsort()
    ordered = keys[order]
    if np.any(np.diff(ordered) == 0):
        raise ValueError("Duplicate input coordinates")
    table = np.full((len(keys), int(np.prod(size))), len(keys), dtype=np.int64)
    for col, offset in enumerate(product(*(range(s) for s in size))):
        delta = (np.array(offset) * dilation - radius) @ pitch[1:]
        query = keys + delta
        pos = ordered.searchsorted(query).clip(max=len(keys) - 1)
        live = ordered[pos] == query
        table[live, col] = order[pos[live]]
    return torch.from_numpy(table).to(coords.device)


def exact_conv(layer, x):
    """Evaluate dense cross-correlation at the active output sites, in bounded FP64 patches.

    Each row is a complete X/Y/Z/C patch with literal zeros at missing sites. This is
    mathematically conv3d with same padding sampled at x.coords. The CPU coordinate map
    is rebuilt for each call. Weights come directly from the released checkpoint layout.
    """
    w = layer.conv.weight
    bias = layer.conv.bias
    size = tuple(w.shape[1:4])
    device = x.feats.device.type
    amp = torch.is_autocast_enabled(device)
    point = size == (1, 1, 1)
    dtype = (torch.get_autocast_dtype(device) if point else torch.float16) if amp else torch.float32
    with torch.autocast(device, enabled=False):
        # Mirror spconv's INPUT and output rounding, separately from the FP64 accumulation.
        f = x.feats.float().to(dtype).double()
        kernel = w.to(dtype).double().reshape(w.shape[0], -1)
        if point:
            # Native torch.mm rounds before the in-place addition of the FP32 bias.
            out = (f @ kernel.T).to(dtype)
            if bias is not None:
                out = (out.double() + bias.double()).to(dtype)
        else:
            rows = neighbour_rows(x.coords, size, np.asarray(layer.dilation))
            f = torch.cat((f, f.new_zeros((1, f.shape[1]))))
            out = f.new_empty((len(x.coords), w.shape[0]), dtype=dtype)
            # At most 48 MiB per unfolded patch matrix, even for the 1024-channel layers.
            chunk = max(1, (48 * 1024**2) // (8 * kernel.shape[1]))
            rounded_bias = None if bias is None else bias.to(dtype).double()
            for start in range(0, len(rows), chunk):
                patch = f[rows[start:start + chunk]].reshape(-1, kernel.shape[1])
                result = patch @ kernel.T
                if rounded_bias is not None:
                    result += rounded_bias
                out[start:start + len(patch)] = result
        return x.replace(out.to(x.dtype))


@contextmanager
def full_precision_products(device):
    restore_tf32 = device == "cuda" and torch.backends.cuda.matmul.allow_tf32
    if restore_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        if restore_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True


class MathAttention:
    """Explicit QKᵀ, softmax, PV. Bound score storage, including for the unpruned decoder."""
    def __init__(self):
        self.sdpa_calls = self.packed_calls = 0

    def sdpa(self, query, key, value, attn_mask=None, dropout_p=0., is_causal=False, *,
             scale=None, enable_gqa=False):
        if dropout_p or is_causal or enable_gqa:
            raise ValueError("Unexpected attention mode in the released inference graph")
        self.sdpa_calls += 1
        dtype = query.dtype
        device = query.device.type
        if torch.is_autocast_enabled(device) and dtype in (torch.float16, torch.bfloat16, torch.float32):
            dtype = torch.get_autocast_dtype(device)
        with torch.autocast(device, enabled=False), full_precision_products(device):
            q, k, v = (x.to(dtype).float() for x in (query, key, value))
            out = q.new_empty((*q.shape[:-1], v.shape[-1]))
            groups = int(np.prod(q.shape[:-2]))
            step = max(1, (1 << 23) // (groups * k.shape[-2]))
            for start in range(0, q.shape[-2], step):
                stop = min(q.shape[-2], start + step)
                scores = (q[..., start:stop, :] @ k.transpose(-2, -1)) * (
                    q.shape[-1] ** -.5 if scale is None else scale)
                if attn_mask is not None:
                    mask = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., start:stop, :]
                    if mask.dtype == torch.bool:
                        scores.masked_fill_(~mask, float("-inf"))
                    else:
                        scores += mask
                probs = torch.softmax(scores, dim=-1)
                # SDPA returns zeros for a fully masked query. Preserve other NaNs as evidence.
                if attn_mask is not None:
                    probs.masked_fill_(torch.isneginf(scores).all(-1, keepdim=True), 0.)
                out[..., start:stop, :] = probs @ v
        return out.to(dtype)

    def attend(self, q, k, v, dropout_p, scale, causal, window):
        if causal or tuple(window) != (-1, -1):
            raise ValueError("Unexpected masked FlashAttention call")
        # The shim evaluates FlashAttention calls in the incoming dtype, outside ambient AMP.
        if k.shape[2] != q.shape[2]:
            if q.shape[2] % k.shape[2]:
                raise ValueError("Incompatible Q and KV head counts")
            k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
            v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
        with torch.autocast(q.device.type, enabled=False):
            out = self.sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                            dropout_p=dropout_p, scale=scale)
        return out.transpose(1, 2)

    def varlen(self, q, k, v, cu_q, cu_k, dropout_p, scale, causal, window):
        self.packed_calls += 1
        result = q.new_zeros((len(q), q.shape[1], v.shape[-1]))
        qs, ks = cu_q.tolist(), cu_k.tolist()
        for a, b, c, d in zip(qs, qs[1:], ks, ks[1:]):
            if b > a and d > c:
                result[a:b] = self.attend(q[None, a:b], k[None, c:d], v[None, c:d],
                                          dropout_p, scale, causal, window)[0]
        return result
