import os
import numpy as np
import torch
import gc
import math
from collections import OrderedDict
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import cv2
from PIL import Image


from detect.ret.dataset import get_data_transforms, MVTecDataset, RealIADDataset
from detect.ret.utils import f1_score_max, get_gaussian_kernel, compute_pro
from detect.ret.sampler import ApproximateGreedyCoresetSampler
from detect.utils import metrics_gpu
from detect.utils.adeval_gpu_aupro import adeval_gpu_aupro


def show_cam_on_image(img: np.ndarray,
                      mask: np.ndarray,
                      use_rgb: bool = False,
                      colormap: int = cv2.COLORMAP_JET,
                      image_weight: float = 0.5) -> np.ndarray:
    """ This function overlays the cam mask on the image as an heatmap.
    By default the heatmap is in BGR format.

    :param img: The base image in RGB or BGR format.
    :param mask: The cam mask.
    :param use_rgb: Whether to use an RGB or BGR heatmap, this should be set to True if 'img' is in RGB format.
    :param colormap: The OpenCV colormap to be used.
    :param image_weight: The final result is image_weight * img + (1-image_weight) * mask.
    :returns: The default image with the cam overlay.
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), colormap)
    if use_rgb:
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255

    if np.max(img) > 1:
        raise Exception(
            "The input image should np.float32 in the range [0, 1]")

    if image_weight < 0 or image_weight > 1:
        raise Exception(
            f"image_weight should be in the range [0, 1].\
                Got: {image_weight}")

    cam = (1 - image_weight) * heatmap + image_weight * img
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)


class PatchBankGPUPageCache:
    """
    LRU page cache for multi-layer patch banks.

    The CPU copy is the source of truth.  A cache page contains a contiguous
    image-index range [start, end) for *all* layers, so the same top-k image
    retrieval result can reuse the loaded pages across layers.

    Args:
        patch_banks: list of CPU/GPU tensors, each [N, Lbank, C_l].
        device: target compute device.
        page_size: number of normal images per cache page.
        max_gpu_pages: maximum resident pages on GPU. Ignored when
            max_gpu_images is provided.
        max_gpu_images: maximum resident normal images on GPU. Converted to
            ceil(max_gpu_images / page_size) pages.
        pin_memory: pin CPU banks to accelerate non_blocking H2D copies. This
            is useful on CUDA, but can be disabled if system memory is tight.
        dtype: optional GPU dtype for cached pages. Keep None for exact dtype.
    """

    def __init__(
        self,
        patch_banks,
        device,
        page_size: int = 32,
        max_gpu_pages: int = 4,
        max_gpu_images: int = None,
        pin_memory: bool = True,
        dtype: torch.dtype = None,
    ):
        if len(patch_banks) == 0:
            raise ValueError("patch_banks must be a non-empty list.")
        if page_size <= 0:
            raise ValueError("page_size must be positive.")

        self.device = torch.device(device)
        self.page_size = int(page_size)
        self.dtype = dtype
        self.cache = OrderedDict()  # page_id -> {start, end, layers}

        if max_gpu_images is not None:
            if max_gpu_images <= 0:
                raise ValueError("max_gpu_images must be positive when provided.")
            max_gpu_pages = max(1, math.ceil(max_gpu_images / self.page_size))

        self.max_gpu_pages = max(1, int(max_gpu_pages))

        # Keep CPU tensors contiguous.  Pinning is optional because pinning a
        # very large bank can transiently increase host-memory pressure.
        self.cpu_banks = []
        first_n = patch_banks[0].shape[0]

        for li, bank in enumerate(patch_banks):
            if bank.ndim != 3:
                raise ValueError(
                    f"patch_banks[{li}] must have shape [N, Lbank, C], got {tuple(bank.shape)}."
                )
            if bank.shape[0] != first_n:
                raise ValueError("All patch banks must share the same N dimension.")

            bank_cpu = bank.detach()
            if bank_cpu.device.type != "cpu":
                bank_cpu = bank_cpu.cpu()
            bank_cpu = bank_cpu.contiguous()

            if pin_memory and self.device.type == "cuda" and not bank_cpu.is_pinned():
                try:
                    bank_cpu = bank_cpu.pin_memory()
                except RuntimeError:
                    # Fallback silently: non-pinned CPU memory is still correct,
                    # only H2D copy overlap is reduced.
                    pass

            self.cpu_banks.append(bank_cpu)

        self.num_layers = len(self.cpu_banks)
        self.num_images = first_n
        self.num_pages = math.ceil(self.num_images / self.page_size)

    @property
    def cached_num_images(self) -> int:
        return sum(page["end"] - page["start"] for page in self.cache.values())

    def clear(self):
        """Release all cached GPU pages."""
        self.cache.clear()

    def _evict_if_needed(self):
        while len(self.cache) >= self.max_gpu_pages:
            self.cache.popitem(last=False)  # LRU page

    def _load_page(self, page_id: int):
        if page_id < 0 or page_id >= self.num_pages:
            raise IndexError(f"page_id {page_id} is out of range [0, {self.num_pages}).")

        start = page_id * self.page_size
        end = min(start + self.page_size, self.num_images)
        layers = []
        for bank_cpu in self.cpu_banks:
            page_cpu = bank_cpu[start:end]
            if self.dtype is None:
                page_gpu = page_cpu.to(self.device, non_blocking=True)
            else:
                page_gpu = page_cpu.to(self.device, dtype=self.dtype, non_blocking=True)
            layers.append(page_gpu)
        return {"start": start, "end": end, "layers": layers}

    def _get_page(self, page_id: int):
        page_id = int(page_id)
        if page_id in self.cache:
            page = self.cache.pop(page_id)
            self.cache[page_id] = page  # refresh LRU order
            return page

        self._evict_if_needed()
        page = self._load_page(page_id)
        self.cache[page_id] = page
        return page

    @torch.no_grad()
    def gather_layer(self, layer_id: int, indices: torch.Tensor) -> torch.Tensor:
        """
        Gather patch features for one layer.

        Args:
            layer_id: layer position in patch_banks, not the DINO block index.
            indices: arbitrary-shaped image indices, usually [B, k].

        Returns:
            Tensor with shape [*indices.shape, Lbank, C_l] on self.device.
        """
        if layer_id < 0 or layer_id >= self.num_layers:
            raise IndexError(f"layer_id {layer_id} is out of range [0, {self.num_layers}).")

        original_shape = tuple(indices.shape)
        flat_cpu = indices.detach().reshape(-1).to("cpu", dtype=torch.long)
        if flat_cpu.numel() == 0:
            bank = self.cpu_banks[layer_id]
            out_shape = (*original_shape, bank.shape[1], bank.shape[2])
            out_dtype = self.dtype if self.dtype is not None else bank.dtype
            return torch.empty(out_shape, device=self.device, dtype=out_dtype)

        min_idx = int(flat_cpu.min().item())
        max_idx = int(flat_cpu.max().item())
        if min_idx < 0 or max_idx >= self.num_images:
            raise IndexError(
                f"patch bank indices out of range: min={min_idx}, max={max_idx}, N={self.num_images}."
            )

        bank = self.cpu_banks[layer_id]
        out_dtype = self.dtype if self.dtype is not None else bank.dtype
        out = torch.empty(
            (flat_cpu.numel(), bank.shape[1], bank.shape[2]),
            device=self.device,
            dtype=out_dtype,
        )

        page_ids = torch.div(flat_cpu, self.page_size, rounding_mode="floor")
        for page_id in torch.unique(page_ids, sorted=False).tolist():
            page = self._get_page(int(page_id))
            start, end = page["start"], page["end"]

            mask = (flat_cpu >= start) & (flat_cpu < end)
            positions_cpu = torch.nonzero(mask, as_tuple=False).flatten()
            local_cpu = flat_cpu[positions_cpu] - start

            positions_dev = positions_cpu.to(self.device, non_blocking=True)
            local_dev = local_cpu.to(self.device, non_blocking=True)
            selected = page["layers"][layer_id].index_select(0, local_dev)
            out.index_copy_(0, positions_dev, selected)

        return out.view(*original_shape, bank.shape[1], bank.shape[2])


    def cache_info(self):
        """Small debug helper for logging cache residency."""
        return {
            "num_images": self.num_images,
            "page_size": self.page_size,
            "num_pages": self.num_pages,
            "max_gpu_pages": self.max_gpu_pages,
            "cached_pages": list(self.cache.keys()),
            "cached_num_images": self.cached_num_images,
        }


@torch.no_grad()
def eval_patch_knn_multilayer_cluster(
    encoder,
    layer_indices,           # list[int], same order as in bank
    cls_banks,               # list[Tensor], each [N, C]
    patch_banks,             # list[Tensor], each [N, L, C]
    test_dataloader,
    device,
    k_image=5,
    resize_mask=256,
    max_ratio=0.0,
    layer_weights = None,      # list[float] or None
    patch_bank_cache: PatchBankGPUPageCache = None,
    use_patch_bank_cache: bool = True,
    patch_bank_page_size: int = 32,
    patch_bank_max_gpu_pages: int = 4,
    patch_bank_max_gpu_images: int = None,
    patch_bank_pin_memory: bool = True,
    patch_knn_k_chunk_size: int = None,
    patch_knn_query_chunk_size: int = None,
):

    """
    Multi-layer patch-KNN.

    cls_banks: list[Tensor], each [N, C]
    patch_banks: list[Tensor], each [N, L, C]
    layer_weights: list[float], length = num_layers, if None then uniform weights
    """

    encoder.eval()
    device = torch.device(device)

    num_layers = len(layer_indices)
    assert len(cls_banks) == num_layers
    assert len(patch_banks) == num_layers

    cls_banks_dev = [cb.to(device) for cb in cls_banks]


    if use_patch_bank_cache:
        if patch_bank_cache is None:
            patch_bank_cache = PatchBankGPUPageCache(
                patch_banks=patch_banks,
                device=device,
                page_size=patch_bank_page_size,
                max_gpu_pages=patch_bank_max_gpu_pages,
                max_gpu_images=patch_bank_max_gpu_images,
                pin_memory=patch_bank_pin_memory,
            )
        patch_banks_dev = None
    else:
        # Original behavior: fastest when GPU memory is sufficient, but may OOM
        # for large multi-class memory banks.
        patch_bank_cache = None
        patch_banks_dev = [pb.to(device) for pb in patch_banks]


    cls_bank_global = cls_banks_dev[-1]            # [N, C]
    cls_bank_global_norm = F.normalize(cls_bank_global, dim=-1)


    if layer_weights is None or len(layer_weights) != num_layers:
        layer_weights = [1.0 / num_layers] * num_layers
    else:
        s = sum(layer_weights)
        if s <= 0:
            layer_weights = [1.0 / num_layers] * num_layers
        else:
            layer_weights = [w / s for w in layer_weights]

    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=1.0).to(device)

    gt_list_px = []
    pr_list_px = []
    gt_list_sp = []
    pr_list_sp = []
    image_paths = []

    for img, gt, label, img_path in test_dataloader:
        img = img.to(device)

        inter = encoder.get_intermediate_layers(
            img,
            n=layer_indices,
            return_class_token=True,
            reshape=False,
            norm=True,
        )

        patch_list = []
        cls_list = []

        for (patch_tok, cls_tok) in inter:
            patch_list.append(patch_tok)   # [B, L, C]
            cls_list.append(cls_tok)       # [B, C]

        # image-level similarity with highest layer CLS
        cls_x_global = cls_list[-1]                        # [B, C]
        cls_x_global_norm = F.normalize(cls_x_global, dim=-1)
        sim_img = torch.matmul(cls_x_global_norm, cls_bank_global_norm.t())  # [B, N]

        k_image_min = min(k_image, sim_img.shape[-1])
        _, topk_idx = torch.topk(sim_img, k_image_min, dim=-1)                   # [B, k_image]

        B, L, C = patch_list[0].shape
        h = w = int(L ** 0.5)

        # 2) multi-layer patch-KNN

        scores_per_layer = []

        for li in range(num_layers):
            q_feat = patch_list[li]  # [B, L, C_l]
            q_feat = F.normalize(q_feat, dim=-1)
            B_l, L_l, C_l = q_feat.shape

            # Optional chunking keeps the temporary tensors
            # neigh_feat/bank_local/sim bounded without changing the result.

            k_total = topk_idx.shape[1]

            k_step = k_total if patch_knn_k_chunk_size is None or patch_knn_k_chunk_size <= 0  else min(k_total, patch_knn_k_chunk_size)
            q_step = L_l if patch_knn_query_chunk_size is None or patch_knn_query_chunk_size <= 0  else min(L_l, patch_knn_query_chunk_size)

            nn_sim = torch.full(
                (B_l, L_l),
                fill_value=-torch.inf,
                device=device,
                dtype=q_feat.dtype,
            )

            for k_start in range(0, k_total, k_step):
                k_end = min(k_start + k_step, k_total)
                topk_chunk = topk_idx[:, k_start:k_end]

                # Gather only the requested normal-image patch pages.  The cache
                # returns [B, k_chunk, Lbank, C_l] on GPU.
                if patch_bank_cache is not None:
                    neigh_feat = patch_bank_cache.gather_layer(li, topk_chunk)
                else:
                    bank_l = patch_banks_dev[li]
                    neigh_feat = bank_l[topk_chunk]

                neigh_feat = neigh_feat.to(device=device, dtype=q_feat.dtype, non_blocking=True)
                neigh_feat = F.normalize(neigh_feat, dim=-1)

                # [B, k_chunk, Lbank, C_l] -> [B, k_chunk * Lbank, C_l]
                bank_local = neigh_feat.reshape(B_l, -1, C_l)
                bank_local_t = bank_local.transpose(1, 2)

                for q_start in range(0, L_l, q_step):
                    q_end = min(q_start + q_step, L_l)
                    sim = torch.bmm(q_feat[:, q_start:q_end], bank_local_t)

                    nn_sim[:, q_start:q_end] = torch.maximum(
                        nn_sim[:, q_start:q_end],
                        sim.max(dim=-1).values,
                    )

                del neigh_feat, bank_local, bank_local_t

            # patch_score_l: [B, L]
            patch_score_l = 1.0 - nn_sim
            scores_per_layer.append(patch_score_l)

        # Multi-layer linear fusion
        # scores_stack: [num_layers, B, L]
        scores_stack = torch.stack(scores_per_layer, dim=0)

        layer_weights_tensor = torch.as_tensor(
            layer_weights,
            device=scores_stack.device,
            dtype=scores_stack.dtype
        ).view(num_layers, 1, 1)

        # patch_scores_batch: [B, L]
        patch_scores_batch = (scores_stack * layer_weights_tensor).sum(dim=0)

        # 3) reshape to patch map and upsample to pixel-level map
        patch_maps = patch_scores_batch.view(B, 1, h, w)  # [B,1,h,w]

        anomaly_map = F.interpolate(
            patch_maps,
            size=resize_mask,
            mode='bilinear',
            align_corners=False
        )  # [B,1,H',W']

        # 4) align GT and apply Gaussian smoothing
        gt = F.interpolate(gt, size=resize_mask, mode='nearest')
        anomaly_map = gaussian_kernel(anomaly_map)

        gt = gt.bool()
        if gt.shape[1] > 1:
            gt = torch.max(gt, dim=1, keepdim=True)[0]

        # 6) collect metrics
        gt_list_px.append(gt)  # [B,1,H,W]
        pr_list_px.append(anomaly_map)  # [B,1,H,W]
        gt_list_sp.append(label)  # [B]
        image_paths.extend(img_path)

        # image-level score: max or top-ratio mean
        if max_ratio == 0:
            sp_score = torch.max(anomaly_map.flatten(1), dim=1)[0]       # [B]
        else:
            amap_flat = anomaly_map.flatten(1)
            k = int(amap_flat.shape[1] * max_ratio)
            sp_score = torch.sort(amap_flat, dim=1, descending=True)[0][:, :k].mean(dim=1)
        pr_list_sp.append(sp_score)

    gt_list_px = torch.cat(gt_list_px, dim=0)[:, 0].cpu().numpy()
    pr_list_px = torch.cat(pr_list_px, dim=0)[:, 0].cpu().numpy()
    gt_list_sp = torch.cat(gt_list_sp).flatten().cpu().numpy()
    pr_list_sp = torch.cat(pr_list_sp).flatten().cpu().numpy()

    if patch_bank_cache is not None:
        patch_bank_cache.clear()

    return gt_list_px, pr_list_px, gt_list_sp, pr_list_sp, image_paths


@torch.no_grad()
def build_memory_bank_multilayer(
    encoder,
    dataset,
    device,
    batch_size: int = 32,
    layer_idx_list=(2, 5, 8, 11),
    num_workers: int = 4,
    downsampling_rate: int = None,
):
    """
    Build an in-memory multi-layer feature bank using DINOv3 intermediate features.

    encoder.get_intermediate_layers(..., n=layer_idx_list, return_class_token=True)
    returns a list whose elements are (patch_tokens, cls_token):
        patch_tokens: [B, L, C]
        cls_token:    [B, C]

    Returns:
      layers:      list[int], sorted layer indices
      cls_banks:   list[Tensor[N, C]], aligned with layers
      patch_banks: list[Tensor[N, L, C]], aligned with layers
    """
    encoder.eval()

    layer_idx_list = sorted(list(layer_idx_list))
    num_layers = len(layer_idx_list)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=True,
    )

    # Collect features per layer, then concatenate
    cls_feats = [[] for _ in range(num_layers)]
    patch_feats = [[] for _ in range(num_layers)]

    for step, (img, label) in enumerate(loader):
        img = img.to(device, non_blocking=True)

        inter = encoder.get_intermediate_layers(
            img,
            n=layer_idx_list,
            return_class_token=True,
            reshape=False,
            norm=True,
        )

        # inter follows the same order as layer_idx_list
        for li, (patch_tok, cls_tok) in enumerate(inter):
            patch_feats[li].append(patch_tok.cpu())  # [B, L, C]
            cls_feats[li].append(cls_tok.cpu())      # [B, C]

    cls_banks = []
    patch_banks = []

    for li in range(num_layers):
        cls_bank_l = torch.cat(cls_feats[li], dim=0)       # [N, C]
        patch_bank_l = torch.cat(patch_feats[li], dim=0)   # [N, L, C]

        if downsampling_rate is not None:
            sampler = ApproximateGreedyCoresetSampler(percentage = downsampling_rate, device=device)
            patch_bank_l = torch.stack([sampler.run(patches) for patches in patch_bank_l])

        cls_banks.append(cls_bank_l)
        patch_banks.append(patch_bank_l)

    return layer_idx_list, cls_banks, patch_banks



def eval_retrieve_uni(model,
                            image_size,
                            dataset_name,
                            data_path,
                            device,
                            batch_size = 32,
                            layer_idx_list = None,
                            k_image = 150,
                            num_workers: int = 0,
                            downsampling_rate: float = None,
                            vis_root = None,
                            print_fn = None,
                            item_list = None,
                            include_pro = False,
                            evaluation_on_gpu = False,
                            vis_size=512,
                            use_patch_bank_cache: bool = True,
                            patch_bank_page_size: int = 32,
                            patch_bank_max_gpu_pages: int = 64,
                            patch_bank_max_gpu_images: int = None,
                            patch_bank_pin_memory: bool = True,
                            patch_knn_k_chunk_size: int = None,
                            patch_knn_query_chunk_size: int = None,
                    ):

    assert dataset_name in ['mvtec', 'visa', 'real-iad'], "Only supports ['mvtec', 'visa', 'real-iad']"

    if item_list is None:
        if dataset_name == 'mvtec':
            item_list = [
                'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
                'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
                'transistor', 'wood', 'zipper'
            ]
        elif dataset_name == 'visa':
             item_list = [
                 'candle', 'capsules', 'cashew', 'chewinggum',
                 'fryum', 'macaroni1', 'macaroni2', 'pcb1', 'pcb2',
                 'pcb3', 'pcb4', 'pipe_fryum'
             ]
        else:
            item_list = [
                 'mint', 'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1',  'u_block', 'usb',
                 'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper'
            ]

    if layer_idx_list is None:
        layer_idx_list = [2, 5, 8, 11]

    data_path = os.path.join(data_path, '1cls') if dataset_name == 'visa' else data_path

    data_transform, gt_transform = get_data_transforms(image_size)

    cls_banks = [[] for _ in layer_idx_list]
    patch_banks = [[] for _ in layer_idx_list]

    for i, item in tqdm(enumerate(item_list), total=len(item_list), desc='Building Memory Bank'):

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        if dataset_name in ['mvtec', 'visa']:
            train_path = os.path.join(data_path, item, 'train')
            train_data = ImageFolder(root=train_path, transform=data_transform)

            train_data.classes = item
            train_data.class_to_idx = {item: i}
            train_data.samples = [(sample[0], i) for sample in train_data.samples]

        else:
            train_data = RealIADDataset(
                root=data_path,
                category=item,
                transform=data_transform,
                gt_transform=gt_transform,
                phase='train'
            )

            train_data.classes = item
            train_data.class_to_idx = {item: i}


        layers, item_cls_banks, item_patch_banks = build_memory_bank_multilayer(
            encoder=model,
            dataset=train_data,
            device=device,
            batch_size=batch_size,
            layer_idx_list=layer_idx_list,
            num_workers=num_workers,
            downsampling_rate = downsampling_rate,
        )

        for idx, (item_cls_bank, item_patch_bank) in enumerate(zip(item_cls_banks, item_patch_banks)):
            cls_banks[idx].append(item_cls_bank)
            patch_banks[idx].append(item_patch_bank)

    cls_banks = [torch.cat(layer_bank, dim=0) for layer_bank in cls_banks]
    patch_banks = [torch.cat(layer_bank, dim=0) for layer_bank in patch_banks]

    if use_patch_bank_cache:
        shared_patch_bank_cache = PatchBankGPUPageCache(
            patch_banks=patch_banks,
            device=device,
            page_size=patch_bank_page_size,
            max_gpu_pages=patch_bank_max_gpu_pages,
            max_gpu_images=patch_bank_max_gpu_images,
            pin_memory=patch_bank_pin_memory,
        )
    else:
        shared_patch_bank_cache = None

    metrics = {}

    for i, item in enumerate(item_list):

        if dataset_name in ['mvtec', 'visa']:

            test_path = os.path.join(data_path, item)
            test_data = MVTecDataset(
                root=test_path,
                transform=data_transform,
                gt_transform=gt_transform,
                phase="test"
            )
        else:
            test_data = RealIADDataset(
                root=data_path,
                category=item,
                transform=data_transform,
                gt_transform=gt_transform,
                phase="test"
            )

        test_dataloader = DataLoader(
            test_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers
        )

        gt_list_px, pr_list_px, gt_list_sp, pr_list_sp, image_paths = eval_patch_knn_multilayer_cluster(
            encoder=model,
            layer_indices=layer_idx_list,
            cls_banks=cls_banks,
            patch_banks=patch_banks,
            test_dataloader=test_dataloader,
            device=device,
            k_image=k_image,
            resize_mask=image_size,
            max_ratio=0.01,
            layer_weights = None,
            patch_bank_cache=shared_patch_bank_cache,
            use_patch_bank_cache=use_patch_bank_cache,
            patch_bank_page_size=patch_bank_page_size,
            patch_bank_max_gpu_pages=patch_bank_max_gpu_pages,
            patch_bank_max_gpu_images=patch_bank_max_gpu_images,
            patch_bank_pin_memory=patch_bank_pin_memory,
            patch_knn_k_chunk_size=patch_knn_k_chunk_size,
            patch_knn_query_chunk_size=patch_knn_query_chunk_size,
        )

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        gt_list_px_flatten, pr_list_px_flatten = gt_list_px.ravel(), pr_list_px.ravel()

        auroc_sp = roc_auc_score(gt_list_sp, pr_list_sp)
        ap_sp = average_precision_score(gt_list_sp, pr_list_sp)
        f1_sp = f1_score_max(gt_list_sp, pr_list_sp)

        if not evaluation_on_gpu:
            auroc_px = roc_auc_score(gt_list_px_flatten, pr_list_px_flatten)
            ap_px = average_precision_score(gt_list_px_flatten, pr_list_px_flatten)
            f1_px = f1_score_max(gt_list_px_flatten, pr_list_px_flatten)

            if include_pro:
                pro = compute_pro(gt_list_px, pr_list_px)
        else:

            px_metrics = metrics_gpu.compute_pixelwise_metrics_gpu(pr_list_px, gt_list_px, device = device)
            auroc_px, ap_px, f1_px = px_metrics["pixel_auroc"], px_metrics["pixel_ap"], px_metrics["pixel_f1"]
            if include_pro:
                pro = adeval_gpu_aupro(pr_list_px, gt_list_px, device = device)
                # pro = metrics_gpu.compute_pro_gpu(pr_list_px, gt_list_px, device = device)['pixel_pro']

        if include_pro:

            metrics[item] = {
                'I-AUROC': auroc_sp, 'I-AP': ap_sp, 'I-F1': f1_sp,
                'P-AUROC': auroc_px, 'P-AP': ap_px, 'P-F1': f1_px, 'PRO': pro
            }

            if print_fn is not None:
                print_fn(
                    f'{item:<15}: '
                    f'I-AUROC: {auroc_sp * 100.0:<6.2f}, I-AP: {ap_sp * 100.0:<6.2f}, I-F1: {f1_sp * 100.0:<6.2f}, '
                    f'P-AUROC: {auroc_px * 100.0:<6.2f}, P-AP: {ap_px * 100.0:<6.2f}, P-F1: {f1_px * 100.0:<6.2f}, PRO: {pro * 100.0:<6.2f}'
                )
        else:

            metrics[item] = {
                'I-AUROC': auroc_sp, 'I-AP': ap_sp, 'I-F1': f1_sp,
                'P-AUROC': auroc_px, 'P-AP': ap_px, 'P-F1': f1_px
            }

            if print_fn is not None:
                print_fn(
                    f'{item:<15}: '
                    f'I-AUROC: {auroc_sp * 100.0:<6.2f}, I-AP: {ap_sp * 100.0:<6.2f}, I-F1: {f1_sp * 100.0:<6.2f}, '
                    f'P-AUROC: {auroc_px * 100.0:<6.2f}, P-AP: {ap_px * 100.0:<6.2f}, P-F1: {f1_px * 100.0:<6.2f}'
                )

        if vis_root is not None:

            pr_list_px = (pr_list_px - np.min(pr_list_px)) / (np.max(pr_list_px) - np.min(pr_list_px))

            for (pixel_pred, gt, image_path) in zip(pr_list_px, gt_list_px, image_paths):

                image = Image.open(image_path).convert("RGB")
                image = np.array(image.resize((vis_size, vis_size))).astype(np.uint8)
                pixel_pred = cv2.resize(pixel_pred, dsize=(vis_size, vis_size), interpolation=cv2.INTER_LINEAR)
                detection_image = show_cam_on_image(image / 255, pixel_pred, use_rgb=True)
                gt = cv2.resize(gt.astype(float), dsize=(vis_size, vis_size), interpolation=cv2.INTER_NEAREST)
                gt = np.repeat(gt[..., None], 3, -1) * 255
                save_image = np.concatenate([detection_image, gt], axis=1)

                if dataset_name in ['mvtec', 'visa']:
                    image_root, image_name = os.path.split(image_path)
                    image_root, anomaly_category = os.path.split(image_root)
                    sample_save_root = os.path.join(vis_root, item, anomaly_category)
                    os.makedirs(sample_save_root, exist_ok=True)
                    Image.fromarray(save_image.astype(np.uint8)).save(os.path.join(sample_save_root, image_name))
                else:
                    image_root, image_name = os.path.split(image_path)
                    image_root, object_name = os.path.split(image_root)
                    image_root, anomaly_category = os.path.split(image_root)
                    sample_save_root = os.path.join(vis_root, item, anomaly_category)
                    os.makedirs(sample_save_root, exist_ok=True)
                    Image.fromarray(save_image.astype(np.uint8)).save(os.path.join(sample_save_root, image_name))

    if print_fn is not None:

        mean_auroc_sp = np.mean([metrics[key]['I-AUROC'] for key in metrics])
        mean_ap_sp = np.mean([metrics[key]['I-AP'] for key in metrics])
        mean_f1_sp = np.mean([metrics[key]['I-F1'] for key in metrics])
        mean_auroc_px = np.mean([metrics[key]['P-AUROC'] for key in metrics])
        mean_ap_px = np.mean([metrics[key]['P-AP'] for key in metrics])
        mean_f1_px = np.mean([metrics[key]['P-F1'] for key in metrics])

        if include_pro:
            mean_pro = np.mean([metrics[key]['PRO'] for key in metrics])
            print_fn(
                f'Mean: '
                'I-AUROC: {:<6.2f}, I-AP: {:<6.2f}, I-F1: {:<6.2f}, '
                'P-AUROC: {:<6.2f}, P-AP: {:<6.2f}, P-F1: {:<6.2f}, PRO: {:<6.2f}'.format(
                    mean_auroc_sp * 100.0, mean_ap_sp * 100.0, mean_f1_sp * 100.0,
                    mean_auroc_px * 100.0, mean_ap_px * 100.0, mean_f1_px * 100.0, mean_pro * 100.0)
            )
        else:
            print_fn(
                'Mean: '
                'I-AUROC: {:<6.2f}, I-AP: {:<6.2f}, I-F1: {:<6.2f}, '
                'P-AUROC: {:<6.2f}, P-AP: {:<6.2f}, P-F1: {:<6.2f}'.format(
                    mean_auroc_sp * 100.0, mean_ap_sp * 100.0, mean_f1_sp * 100.0,
                    mean_auroc_px * 100.0, mean_ap_px * 100.0, mean_f1_px * 100.0)
            )

    if shared_patch_bank_cache is not None:
        shared_patch_bank_cache.clear()

    return metrics
