import os
import numpy as np
import torch
import gc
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
    patch_banks_dev = [pb.to(device) for pb in patch_banks]

    cls_bank_global = cls_banks_dev[-1]            # [N, C]
    cls_bank_global_norm = F.normalize(cls_bank_global, dim=-1)

    # layer weights (default: uniform)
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
            bank_l = patch_banks_dev[li]  # [N, Lbank, C_l]

            B_l, L_l, C_l = q_feat.shape

            # For each sample in the batch, gather its own top-k retrieved normal images.
            # neigh_feat: [B, k_image, Lbank, C_l]
            neigh_feat = bank_l[topk_idx]

            q_feat = F.normalize(q_feat, dim=-1)  # [B, L, C_l]
            neigh_feat = F.normalize(neigh_feat, dim=-1)  # [B, k_image, Lbank, C_l]

            # Flatten retrieved normal patches per sample:
            # [B, k_image, Lbank, C_l] -> [B, k_image * Lbank, C_l]
            bank_local = neigh_feat.reshape(B_l, -1, C_l)

            # Batch matrix multiplication:
            # q_feat:                  [B, L, C_l]
            # bank_local.transpose:    [B, C_l, k_image * Lbank]
            # sim:                     [B, L, k_image * Lbank]

            sim = torch.bmm(q_feat, bank_local.transpose(1, 2))

            # For each query patch, find the nearest normal patch among retrieved images.
            # nn_sim: [B, L]
            nn_sim = sim.max(dim=-1).values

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



def get_default_item_list(dataset_name):
    """Return the default evaluation categories in a stable order."""
    default_items = {
        'mvtec': [
            'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
            'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
            'transistor', 'wood', 'zipper',
        ],
        'visa': [
            'candle', 'capsules', 'cashew', 'chewinggum',
            'fryum', 'macaroni1', 'macaroni2', 'pcb1', 'pcb2',
            'pcb3', 'pcb4', 'pipe_fryum',
        ],
        'mpdd': [
            'bracket_black', 'bracket_brown', 'bracket_white',
            'connector', 'metal_plate', 'tubes',
        ],
        'real-iad': [
            'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
            'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
            'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
            'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'u_block', 'usb',
            'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper',
        ],
    }
    if dataset_name not in default_items:
        raise ValueError(f"Unsupported evaluation dataset: {dataset_name}")
    return default_items[dataset_name]


def eval_retrieve_sep(model,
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
                            vis_size = 512,
                      ):

    assert dataset_name in ['mvtec', 'visa', 'real-iad', 'mpdd'], "Only supports ['mvtec', 'visa', 'real-iad', 'mpdd']"

    if item_list is None:
        item_list = get_default_item_list(dataset_name)

    if layer_idx_list is None:
        layer_idx_list = [2, 5, 8, 11]

    data_path = os.path.join(data_path, '1cls') if dataset_name == 'visa' else data_path

    data_transform, gt_transform = get_data_transforms(image_size)

    metrics = {}

    for i, item in enumerate(item_list):

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        if dataset_name in ['mvtec', 'visa', 'mpdd']:
            train_path = os.path.join(data_path, item, 'train')
            train_data = ImageFolder(root=train_path, transform=data_transform)

            train_data.classes = item
            train_data.class_to_idx = {item: i}
            train_data.samples = [(sample[0], i) for sample in train_data.samples]

            test_path = os.path.join(data_path, item)

            test_data = MVTecDataset(
                root=test_path,
                transform=data_transform,
                gt_transform=gt_transform,
                phase="test"
            )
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

            test_data = RealIADDataset(
                root=data_path,
                category=item,
                transform=data_transform,
                gt_transform=gt_transform,
                phase="test"
            )

        layers, cls_banks, patch_banks = build_memory_bank_multilayer(
            encoder=model,
            dataset=train_data,
            device=device,
            batch_size=batch_size,
            layer_idx_list=layer_idx_list,
            num_workers=num_workers,
            downsampling_rate = downsampling_rate,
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
            layer_weights=None,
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
                # pro = metrics_gpu.compute_pro_gpu(pr_list_px, gt_list_px, device = device)['pixel_pro']
                pro = adeval_gpu_aupro(pr_list_px, gt_list_px, device = device)

        if include_pro:

            metrics[item] = {
                'I-AUROC': auroc_sp, 'I-AP': ap_sp, 'I-F1': f1_sp,
                'P-AUROC': auroc_px, 'P-AP': ap_px, 'P-F1': f1_px, 'PRO': pro
            }

            if print_fn is not None:
                print_fn(
                    f'{item:<15}: '
                    f'I-AUROC: {auroc_sp*100.0:<6.2f}, I-AP: {ap_sp*100.0:<6.2f}, I-F1: {f1_sp*100.0:<6.2f}, '
                    f'P-AUROC: {auroc_px*100.0:<6.2f}, P-AP: {ap_px*100.0:<6.2f}, P-F1: {f1_px*100.0:<6.2f}, PRO: {pro*100.0:<6.2f}'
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
                    mean_auroc_sp*100.0, mean_ap_sp*100.0, mean_f1_sp*100.0,
                    mean_auroc_px*100.0, mean_ap_px*100.0, mean_f1_px*100.0, mean_pro*100.0)
            )
        else:
            print_fn(
                    'Mean: '
                    'I-AUROC: {:<6.2f}, I-AP: {:<6.2f}, I-F1: {:<6.2f}, '
                    'P-AUROC: {:<6.2f}, P-AP: {:<6.2f}, P-F1: {:<6.2f}'.format(
                        mean_auroc_sp*100.0, mean_ap_sp*100.0, mean_f1_sp*100.0,
                        mean_auroc_px*100.0, mean_ap_px*100.0, mean_f1_px*100.0)
            )

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return metrics
