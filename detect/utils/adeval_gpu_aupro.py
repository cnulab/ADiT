"""
Standalone ADEval-style GPU AUPRO implementation.

Core algorithm exported from ADEval's CUDA path:
1. Compute connected components / PRO weights on CPU with OpenCV.
2. Resize anomaly maps to target-mask resolution when needed.
3. Accumulate weighted pixel-level histograms on GPU with torch.histc.
4. Integrate the PRO curve over FPR <= fpr_limit, default 0.3.

Typical usage
-------------
One-shot:
    aupro = adeval_gpu_aupro(preds, masks, nstrips=1000)

Streaming:
    metric = ADEvalGPUAUPRO(min_score=0.0, max_score=1.0, nstrips=1000)
    for anomaps, masks in loader:
        metric.update(anomaps, masks)
    aupro = metric.compute()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


ArrayLike = Union[np.ndarray, Tensor]
BatchLike = Union[ArrayLike, Sequence[ArrayLike]]


def _as_tensor(x: ArrayLike) -> Tensor:
    if torch.is_tensor(x):
        return x
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(x)!r}.")


def _iter_2d_images(x: BatchLike) -> Iterator[Tensor]:
    """Yield 2D images from HxW, BxHxW, Bx1xHxW, list[HxW]."""
    if isinstance(x, (list, tuple)):
        for item in x:
            yield from _iter_2d_images(item)
        return

    t = _as_tensor(x)

    if t.ndim == 2:
        yield t
    elif t.ndim == 3:
        # B,H,W
        for i in range(t.shape[0]):
            yield t[i]
    elif t.ndim == 4:
        # B,1,H,W
        if t.shape[1] != 1:
            raise ValueError(f"Expected shape Bx1xHxW for 4D input, got {tuple(t.shape)}.")
        for i in range(t.shape[0]):
            yield t[i, 0]
    else:
        raise ValueError(f"Expected 2D/3D/4D tensor-like input, got shape {tuple(t.shape)}.")


def _minmax_from_preds(preds: BatchLike) -> Tuple[float, float]:
    mins, maxs = [], []
    for pred in _iter_2d_images(preds):
        pred = pred.detach() if torch.is_tensor(pred) else pred
        mins.append(float(pred.min()))
        maxs.append(float(pred.max()))
    if not mins:
        raise ValueError("Empty preds.")
    min_score, max_score = min(mins), max(maxs)
    if not min_score < max_score:
        raise ValueError(
            f"min_score must be smaller than max_score, got {min_score} and {max_score}. "
            "AUPRO is undefined for constant predictions under ADEval-style binning."
        )
    return min_score, max_score


def _pro_weight_np(gt_mask: np.ndarray) -> np.ndarray:
    """
    Convert a binary anomaly mask to ADEval-style PRO weights.

    Each connected anomalous region contributes total weight 1:
        pixel_weight = 1 / region_area
    Background pixels keep weight 0.
    """
    gt_mask = np.asarray(gt_mask)
    if gt_mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {gt_mask.shape}.")

    binary = (gt_mask != 0).astype(np.uint8)
    num_labels, comp_mask, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8, ltype=cv2.CV_32S
    )

    weighted = np.zeros(binary.shape, dtype=np.float32)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > 0:
            weighted[comp_mask == label] = 1.0 / float(area)
    return weighted


def _pro_weight_from_tensor(gt_mask: Tensor) -> Tensor:
    """CPU/OpenCV connected components, returned as a CPU float32 tensor."""
    mask_np = gt_mask.detach().cpu().numpy()
    return torch.from_numpy(_pro_weight_np(mask_np))


def _resize_to_mask(pred: Tensor, mask_shape: Tuple[int, int]) -> Tensor:
    """Bilinearly resize a 2D anomaly map to the mask HxW."""
    if tuple(pred.shape[-2:]) == tuple(mask_shape):
        return pred

    pred_4d = pred.reshape(1, 1, int(pred.shape[-2]), int(pred.shape[-1])).float()
    resized = F.interpolate(pred_4d, size=mask_shape, mode="bilinear", align_corners=False)
    return resized.reshape(mask_shape)


def _histogram_bins_cuda(values: Tensor, bins: int, min_score: float, max_score: float) -> Tensor:
    """
    CUDA histogram with two ADEval overflow bins:
    stat[0]    : values < min_score
    stat[1:-1] : values in [min_score, max_score)
    stat[-1]   : values >= max_score
    """
    values = values.reshape(-1)
    stat = torch.zeros(bins + 2, dtype=torch.float64, device=values.device)

    if values.numel() == 0:
        return stat

    torch.histc(values, bins=bins, min=min_score, max=max_score, out=stat[1:-1])
    stat[0] = values.lt(min_score).count_nonzero()
    stat[-1] = values.ge(max_score).count_nonzero()
    return stat


def _safe_divide_np(num: np.ndarray, den: np.ndarray, fill: float = 0.0) -> np.ndarray:
    out = np.full_like(num, fill_value=fill, dtype=np.float64)
    np.divide(num, den, out=out, where=den != 0)
    return out


def _integrate_pro_until_fpr(
    fpr_desc: np.ndarray,
    pro_desc: np.ndarray,
    fpr_limit: float,
) -> float:
    """
    Integrate PRO over FPR in [0, fpr_limit] with linear interpolation.

    ADEval reverses descending FPR/PRO arrays before trapezoidal integration.
    This function follows the same curve orientation and clips/interpolates at fpr_limit.
    """
    if not (0.0 < fpr_limit <= 1.0):
        raise ValueError(f"fpr_limit must be in (0, 1], got {fpr_limit}.")

    x = np.asarray(fpr_desc, dtype=np.float64)[::-1]
    y = np.asarray(pro_desc, dtype=np.float64)[::-1]

    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        raise ValueError("Not enough valid FPR/PRO points to integrate AUPRO.")

    # Ensure nondecreasing FPR after reversing. Duplicate FPR points are allowed by np.trapz,
    # but interpolation is cleaner if we keep original order and handle search carefully.
    if x[0] > fpr_limit:
        return 0.0

    if x[-1] < fpr_limit:
        # This normally should not happen for pixel-level ROC with background pixels.
        # Keep ADEval-style normalization by the requested fpr_limit.
        clip_x = x
        clip_y = y
    else:
        right = int(np.searchsorted(x, fpr_limit, side="right"))
        clip_x = x[:right].copy()
        clip_y = y[:right].copy()

        if clip_x.size == 0:
            clip_x = np.array([0.0], dtype=np.float64)
            clip_y = np.array([float(y[0])], dtype=np.float64)

        if not np.isclose(clip_x[-1], fpr_limit):
            # Interpolate y at fpr_limit between x[right-1] and x[right].
            lo = max(right - 1, 0)
            hi = min(right, x.size - 1)
            if hi == lo or np.isclose(x[hi], x[lo]):
                y_limit = y[lo]
            else:
                ratio = (fpr_limit - x[lo]) / (x[hi] - x[lo])
                y_limit = y[lo] + ratio * (y[hi] - y[lo])
            clip_x = np.concatenate([clip_x, np.array([fpr_limit], dtype=np.float64)])
            clip_y = np.concatenate([clip_y, np.array([y_limit], dtype=np.float64)])

    area = float(np.trapz(clip_y, clip_x))
    return area / float(fpr_limit)


@dataclass
class ADEvalGPUAUPRO:
    """
    Streaming ADEval-style GPU AUPRO metric.

    Parameters
    ----------
    min_score, max_score:
        Histogram bounds for anomaly scores. For streaming evaluation, provide
        stable bounds such as 0/1 for normalized anomaly maps. Scores outside
        the range are counted in overflow bins.
    nstrips:
        Number of histogram bins. ADEval defaults to 1000.
    fpr_limit:
        AUPRO integration limit. Common anomaly-detection setting is 0.3.
    device:
        CUDA device. Defaults to "cuda".
    resize:
        If True, resize each anomaly map to its corresponding mask size.
    """

    min_score: float
    max_score: float
    nstrips: int = 1000
    fpr_limit: float = 0.3
    device: Union[str, torch.device] = "cuda"
    resize: bool = True

    def __post_init__(self) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available, but ADEvalGPUAUPRO requires a CUDA device.")
        self.device = torch.device(self.device)
        if self.device.type != "cuda":
            raise ValueError(f"Expected a CUDA device, got {self.device}.")
        if not self.min_score < self.max_score:
            raise ValueError("min_score must be smaller than max_score.")
        if not isinstance(self.nstrips, int) or self.nstrips < 5:
            raise ValueError("nstrips must be an integer >= 5.")
        if not (0.0 < float(self.fpr_limit) <= 1.0):
            raise ValueError("fpr_limit must be in (0, 1].")
        self.reset()

    def reset(self) -> None:
        self.pos_stat = torch.zeros(self.nstrips + 2, dtype=torch.float64, device=self.device)
        self.neg_stat = torch.zeros_like(self.pos_stat)
        self.weighted_pos_stat = torch.zeros_like(self.pos_stat)
        self.weighted_neg_stat = torch.zeros_like(self.pos_stat)

    @torch.no_grad()
    def update(self, preds: BatchLike, targets: BatchLike) -> None:
        """
        Add one image, one batch, or a list of anomaly maps/masks.

        preds:
            Anomaly maps with shape HxW, BxHxW, Bx1xHxW, or list of HxW arrays/tensors.
        targets:
            Binary masks with the same batch structure. Nonzero pixels are anomalous.
        """
        pred_iter = list(_iter_2d_images(preds))
        target_iter = list(_iter_2d_images(targets))
        if len(pred_iter) != len(target_iter):
            raise ValueError(f"preds and targets have different lengths: {len(pred_iter)} vs {len(target_iter)}.")

        for pred, target in zip(pred_iter, target_iter):
            if target.ndim != 2:
                raise ValueError(f"Expected a 2D target mask, got shape {tuple(target.shape)}.")

            if self.resize:
                pred = _resize_to_mask(pred, tuple(target.shape[-2:]))
            elif tuple(pred.shape[-2:]) != tuple(target.shape[-2:]):
                raise ValueError(
                    f"pred and target shapes do not match: {tuple(pred.shape)} vs {tuple(target.shape)}. "
                    "Set resize=True to match ADEval behavior."
                )

            # ADEval computes connected components / PRO weights via OpenCV on CPU,
            # then moves the weighted target to GPU for histogram accumulation.
            pro_target_cpu = _pro_weight_from_tensor(target)

            pred_cuda = pred.to(self.device, dtype=torch.float32, non_blocking=True)
            pro_target = pro_target_cpu.to(self.device, dtype=torch.float32, non_blocking=True)

            self._accumulate_one(pred_cuda, pro_target)

    def _accumulate_one(self, pred: Tensor, pro_target: Tensor) -> None:
        if pred.shape != pro_target.shape:
            raise ValueError(f"pred and pro_target shapes do not match: {tuple(pred.shape)} vs {tuple(pro_target.shape)}.")

        pred = pred.reshape(-1)
        pro_target = pro_target.reshape(-1)

        pos = pro_target.ne(0)
        neg = ~pos

        # Negative pixels have weight 1.
        hist_neg = _histogram_bins_cuda(pred[neg], self.nstrips, self.min_score, self.max_score)
        self.neg_stat.add_(hist_neg)
        self.weighted_neg_stat.add_(hist_neg)

        if pos.any():
            pred_pos = pred[pos]
            w_pos = pro_target[pos]

            # torch.histc has no weighted histogram. ADEval loops over unique weights
            # where each connected component has weight 1 / region_area.
            for wt in torch.unique(w_pos):
                hist_pos = _histogram_bins_cuda(pred_pos[w_pos == wt], self.nstrips, self.min_score, self.max_score)
                self.pos_stat.add_(hist_pos)
                self.weighted_pos_stat.add_(hist_pos, alpha=float(wt))

    def _weighted_roc_np(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return ADEval-style weighted ROC as numpy arrays:
            fpr: false-positive rate over background pixels
            pro: weighted true-positive rate, i.e. per-region overlap
        """
        weighted_pos = self.weighted_pos_stat
        weighted_neg = self.weighted_neg_stat

        total_pos = float(weighted_pos.sum().detach().cpu())
        total_neg = float(weighted_neg.sum().detach().cpu())
        if total_pos <= 0:
            raise ValueError("AUPRO is undefined because no anomalous connected component was found.")
        if total_neg <= 0:
            raise ValueError("AUPRO is undefined because no background pixel was found.")

        fn = torch.cumsum(weighted_pos, dim=0)[:-1]
        tn = torch.cumsum(weighted_neg, dim=0)[:-1]
        tp = weighted_pos.sum() - fn
        fp = weighted_neg.sum() - tn

        fn_np = fn.detach().cpu().numpy()
        tn_np = tn.detach().cpu().numpy()
        tp_np = tp.detach().cpu().numpy()
        fp_np = fp.detach().cpu().numpy()

        pro = _safe_divide_np(tp_np, tp_np + fn_np, fill=0.0)
        fpr = _safe_divide_np(fp_np, fp_np + tn_np, fill=0.0)
        return fpr, pro

    @torch.no_grad()
    def compute(self) -> float:
        """Return normalized AUPRO over FPR <= fpr_limit."""
        fpr, pro = self._weighted_roc_np()
        return float(_integrate_pro_until_fpr(fpr, pro, float(self.fpr_limit)))


@torch.no_grad()
def adeval_gpu_aupro(
    preds: BatchLike,
    targets: BatchLike,
    *,
    min_score: Optional[float] = None,
    max_score: Optional[float] = None,
    nstrips: int = 1000,
    fpr_limit: float = 0.3,
    device: Union[str, torch.device] = "cuda",
    resize: bool = True,
) -> float:
    """
    One-shot ADEval-style GPU AUPRO.

    For large datasets, prefer ADEvalGPUAUPRO with explicit min_score/max_score
    and call update() inside your validation loop.
    """
    if min_score is None or max_score is None:
        inferred_min, inferred_max = _minmax_from_preds(preds)
        min_score = inferred_min if min_score is None else min_score
        max_score = inferred_max if max_score is None else max_score

    metric = ADEvalGPUAUPRO(
        min_score=float(min_score),
        max_score=float(max_score),
        nstrips=nstrips,
        fpr_limit=fpr_limit,
        device=device,
        resize=resize,
    )
    metric.update(preds, targets)
    return metric.compute()
