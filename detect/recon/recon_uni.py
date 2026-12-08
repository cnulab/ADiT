import os
import numpy as np
import torch
import gc
from tqdm import tqdm
from torch.utils.data import DataLoader, ConcatDataset

from torchvision.datasets import ImageFolder
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
import cv2
from PIL import Image
import random
import torch.nn as nn
from detect.utils import metrics_gpu
from detect.utils.adeval_gpu_aupro import adeval_gpu_aupro

from functools import partial
from torch.nn.init import trunc_normal_

from .dataset import get_data_transforms, MVTecDataset, RealIADDataset
from .models.vision_transformer import Block as VitBlock, LinearAttention2
from .models.uad import ViTill, ViTillv2, Recon
from .optimizers import StableAdamW
from .utils import evaluation_batch, global_cosine, regional_cosine_hm_percent, WarmCosineScheduler, WarmupCosineScheduler, global_cosine_hm_adaptive, global_cosine_hm_percent
from .utils import f1_score_max, get_gaussian_kernel, compute_pro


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


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_recon_uni(encoder,
                    image_size,
                    dataset_name,
                    data_path,
                    device,
                    batch_size = 16,
                    num_workers: int = 4,
                    ckpt_root = None,
                    print_fn = None,
                    item_list = None,
                    total_iters = 40000,
                    evaluation_pre_step = 5000,
                    evaluation_on_gpu = False,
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
                'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'u_block', 'usb',
                'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper'
            ]

    setup_seed(1)
    data_path = os.path.join(data_path, '1cls') if dataset_name == 'visa' else data_path
    data_transform, gt_transform = get_data_transforms(image_size)

    train_data_list = []
    test_data_list = []

    for i, item in enumerate(item_list):

        if dataset_name in ['mvtec', 'visa']:
            train_path = os.path.join(data_path, item, 'train')
            train_data = ImageFolder(root=train_path, transform=data_transform)

            train_data.classes = item
            train_data.class_to_idx = {item: i}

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

        train_data_list.append(train_data)
        test_data_list.append(test_data)

    train_data = ConcatDataset(train_data_list)
    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                                   drop_last=True)

    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    if encoder.model_name == 'adit_small':
        embed_dim, num_heads = encoder.embed_dim, 4
    elif encoder.model_name == 'adit_base':
        embed_dim, num_heads = encoder.embed_dim, 6
    elif encoder.model_name == 'adit_large':
        embed_dim, num_heads = encoder.embed_dim, 8
    else:
        raise NotImplementedError('Unsupported encoder type')

    print_fn(f'#Num Head: {num_heads}')

    dropout = 0.25
    bottleneck = []
    bottleneck.append(nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(p=dropout)))
    bottleneck.append(nn.Sequential(nn.Linear(256, embed_dim * 4), nn.GELU(), nn.Dropout(p=dropout),
                                    nn.Linear(embed_dim * 4, embed_dim), nn.Dropout(p=dropout)))
    bottleneck = nn.ModuleList(bottleneck)

    decoder = []
    for i in range(8):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                       attn=LinearAttention2)
        decoder.append(blk)
    decoder = nn.ModuleList(decoder)

    model = Recon(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=target_layers,
                   fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder)
    model = model.to(device)
    model.init_weights()

    trainable = nn.ModuleList([bottleneck, decoder])

    if dataset_name in ['mvtec', 'visa']:
        trainable_params = [{'params': bottleneck[0].parameters(), 'lr': 2e-4},
                            {'params': bottleneck[1].parameters()},
                            {'params': decoder.parameters()}]
    else:
        trainable_params = [{'params': bottleneck[0].parameters()},
                            {'params': bottleneck[1].parameters()},
                            {'params': decoder.parameters()}]

    optimizer = StableAdamW(trainable_params, lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=False, eps=1e-10)
    lr_scheduler = WarmupCosineScheduler(optimizer, final_ratio=1.0, total_epochs=total_iters,
                                         warmup_epochs=100)

    if print_fn:
        print_fn('train image number:{}'.format(len(train_data)))

    it = 0

    for epoch in range(int(np.ceil(total_iters / len(train_dataloader)))):
        model.train()
        model.encoder.eval()

        loss_list = []

        for img, label in train_dataloader:
            img = img.to(device)
            en, de = model(img)

            loss = global_cosine_hm_adaptive(en, de, y=3)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)

            optimizer.step()
            loss_list.append(loss.item())
            lr_scheduler.step()

            if (it + 1) % evaluation_pre_step == 0:

                metrics = {}

                for item, test_data in zip(item_list, test_data_list):
                    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)

                    gt_list_px, pr_list_px, gt_list_sp, pr_list_sp, image_paths = \
                        evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)

                    gt_list_px_flatten, pr_list_px_flatten = gt_list_px.ravel(), pr_list_px.ravel()

                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

                    auroc_sp = roc_auc_score(gt_list_sp, pr_list_sp)
                    ap_sp = average_precision_score(gt_list_sp, pr_list_sp)
                    f1_sp = f1_score_max(gt_list_sp, pr_list_sp)

                    if not evaluation_on_gpu:
                        auroc_px = roc_auc_score(gt_list_px_flatten, pr_list_px_flatten)
                        ap_px = average_precision_score(gt_list_px_flatten, pr_list_px_flatten)
                        f1_px = f1_score_max(gt_list_px_flatten, pr_list_px_flatten)
                    else:
                        px_metrics = metrics_gpu.compute_pixelwise_metrics_gpu(pr_list_px, gt_list_px, device=device)
                        auroc_px, ap_px, f1_px = px_metrics["pixel_auroc"], px_metrics["pixel_ap"], px_metrics[
                            "pixel_f1"]

                    metrics[item] = {
                        'I-AUROC': auroc_sp, 'I-AP': ap_sp, 'I-F1': f1_sp,
                        'P-AUROC': auroc_px, 'P-AP': ap_px, 'P-F1': f1_px
                    }

                    if print_fn:
                        print_fn(
                            f'{item:<15}: '
                            f'I-AUROC: {auroc_sp * 100.0:<6.2f}, I-AP: {ap_sp * 100.0:<6.2f}, I-F1: {f1_sp * 100.0:<6.2f}, '
                            f'P-AUROC: {auroc_px * 100.0:<6.2f}, P-AP: {ap_px * 100.0:<6.2f}, P-F1: {f1_px * 100.0:<6.2f}'
                        )

                if print_fn:
                    mean_auroc_sp = np.mean([metrics[key]['I-AUROC'] for key in metrics])
                    mean_ap_sp = np.mean([metrics[key]['I-AP'] for key in metrics])
                    mean_f1_sp = np.mean([metrics[key]['I-F1'] for key in metrics])
                    mean_auroc_px = np.mean([metrics[key]['P-AUROC'] for key in metrics])
                    mean_ap_px = np.mean([metrics[key]['P-AP'] for key in metrics])
                    mean_f1_px = np.mean([metrics[key]['P-F1'] for key in metrics])

                    print_fn(
                        'Mean: '
                        'I-AUROC: {:<6.2f}, I-AP: {:<6.2f}, I-F1: {:<6.2f}, '
                        'P-AUROC: {:<6.2f}, P-AP: {:<6.2f}, P-F1: {:<6.2f}'.format(
                            mean_auroc_sp * 100.0, mean_ap_sp * 100.0, mean_f1_sp * 100.0,
                            mean_auroc_px * 100.0, mean_ap_px * 100.0, mean_f1_px * 100.0)
                    )

                torch.save({'bottleneck': bottleneck.state_dict(),
                            'decoder': decoder.state_dict()}, os.path.join(ckpt_root, f"{dataset_name}_{it}.pth"))

                model.train()
                model.encoder.eval()

            it += 1
            if it == total_iters:
                break

        torch.save({'bottleneck': bottleneck.state_dict(),
                    'decoder': decoder.state_dict()}, os.path.join(ckpt_root, f"{dataset_name}_final.pth"))

        if print_fn:
            print_fn('iter [{}/{}], loss:{:.4f}'.format(it, total_iters, np.mean(loss_list)))



@torch.no_grad()
def test_recon_uni(encoder,
                   image_size,
                   dataset_name,
                   data_path,
                   device,
                   batch_size = 16,
                   num_workers: int = 4,
                   ckpt_root = None,
                   vis_root=None,
                   print_fn = None,
                   item_list = None,
                   vis_size=512,
                   evaluation_on_gpu = False,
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
                'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'u_block', 'usb',
                'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper'
            ]

    setup_seed(1)
    data_path = os.path.join(data_path, '1cls') if dataset_name == 'visa' else data_path
    data_transform, gt_transform = get_data_transforms(image_size)

    test_data_list = []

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

        test_data_list.append(test_data)


    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    if encoder.model_name == 'adit_small':
        embed_dim, num_heads = encoder.embed_dim, 4
    elif encoder.model_name == 'adit_base':
        embed_dim, num_heads = encoder.embed_dim, 6
    elif encoder.model_name == 'adit_large':
        embed_dim, num_heads = encoder.embed_dim, 8

    dropout = 0.
    bottleneck = []
    bottleneck.append(nn.Sequential(nn.Linear(embed_dim, 256), nn.Dropout(p=dropout)))
    bottleneck.append(nn.Sequential(nn.Linear(256, embed_dim * 4), nn.GELU(), nn.Dropout(p=dropout),
                                    nn.Linear(embed_dim * 4, embed_dim), nn.Dropout(p=dropout)))
    bottleneck = nn.ModuleList(bottleneck)

    decoder = []
    for i in range(8):
        blk = VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                       qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                       attn=LinearAttention2)
        decoder.append(blk)
    decoder = nn.ModuleList(decoder)

    model = Recon(encoder=encoder, bottleneck=bottleneck, decoder=decoder, target_layers=target_layers,
                   fuse_layer_encoder=fuse_layer_encoder, fuse_layer_decoder=fuse_layer_decoder)

    state_dict = torch.load(os.path.join(ckpt_root, f"{dataset_name}_final.pth"))
    model.bottleneck.load_state_dict(state_dict['bottleneck'])
    model.decoder.load_state_dict(state_dict['decoder'])
    model = model.to(device)
    model.eval()

    metrics = {}

    for item, test_data in zip(item_list, test_data_list):
        test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        gt_list_px, pr_list_px, gt_list_sp, pr_list_sp, image_paths = \
            evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)

        gt_list_px_flatten, pr_list_px_flatten = gt_list_px.ravel(), pr_list_px.ravel()

        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        auroc_sp = roc_auc_score(gt_list_sp, pr_list_sp)
        ap_sp = average_precision_score(gt_list_sp, pr_list_sp)
        f1_sp = f1_score_max(gt_list_sp, pr_list_sp)

        if not evaluation_on_gpu:
            auroc_px = roc_auc_score(gt_list_px_flatten, pr_list_px_flatten)
            ap_px = average_precision_score(gt_list_px_flatten, pr_list_px_flatten)
            f1_px = f1_score_max(gt_list_px_flatten, pr_list_px_flatten)
            pro = compute_pro(gt_list_px, pr_list_px)

        else:
            px_metrics = metrics_gpu.compute_pixelwise_metrics_gpu(pr_list_px, gt_list_px, device=device)
            auroc_px, ap_px, f1_px = px_metrics["pixel_auroc"], px_metrics["pixel_ap"], px_metrics[
                "pixel_f1"]
            # pro = metrics_gpu.compute_pro_gpu(pr_list_px, gt_list_px, device=device)['pixel_pro']
            pro = adeval_gpu_aupro(pr_list_px, gt_list_px, device=device)

        metrics[item] = {
            'I-AUROC': auroc_sp, 'I-AP': ap_sp, 'I-F1': f1_sp,
            'P-AUROC': auroc_px, 'P-AP': ap_px, 'P-F1': f1_px, 'PRO': pro
        }

        if print_fn:
            print_fn(
                f'{item:<15}: '
                f'I-AUROC: {auroc_sp * 100.0:<6.2f}, I-AP: {ap_sp * 100.0:<6.2f}, I-F1: {f1_sp * 100.0:<6.2f}, '
                f'P-AUROC: {auroc_px * 100.0:<6.2f}, P-AP: {ap_px * 100.0:<6.2f}, P-F1: {f1_px * 100.0:<6.2f}, PRO: {pro * 100.0:<6.2f}'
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


    if print_fn:
        mean_auroc_sp = np.mean([metrics[key]['I-AUROC'] for key in metrics])
        mean_ap_sp = np.mean([metrics[key]['I-AP'] for key in metrics])
        mean_f1_sp = np.mean([metrics[key]['I-F1'] for key in metrics])
        mean_auroc_px = np.mean([metrics[key]['P-AUROC'] for key in metrics])
        mean_ap_px = np.mean([metrics[key]['P-AP'] for key in metrics])
        mean_f1_px = np.mean([metrics[key]['P-F1'] for key in metrics])
        mean_pro = np.mean([metrics[key]['PRO'] for key in metrics])

        print_fn(
            f'Mean: '
            'I-AUROC: {:<6.2f}, I-AP: {:<6.2f}, I-F1: {:<6.2f}, '
            'P-AUROC: {:<6.2f}, P-AP: {:<6.2f}, P-F1: {:<6.2f}, PRO: {:<6.2f}'.format(
                mean_auroc_sp * 100.0, mean_ap_sp * 100.0, mean_f1_sp * 100.0,
                mean_auroc_px * 100.0, mean_ap_px * 100.0, mean_f1_px * 100.0, mean_pro * 100.0)
        )

    return metrics

