import os
import argparse
import torch
import numpy as np
from models import get_model
from detect.utils.custom_logger import create_logger
from detect.recon import train_recon_seq, test_recon_seq


HF_MODEL_REPOS = {
    "adit/adit_small": "XimiaoZhang/ADiT-Small",
    "adit/adit_base": "XimiaoZhang/ADiT-Base",
    "adit/adit_large": "XimiaoZhang/ADiT-Large",
}

def parse_bool(value):
    value = value.lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("Expected 'true' or 'false'.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluation single-class reconstruction.")
    parser.add_argument("--data_root", default='data', type=str)
    parser.add_argument("--dataset_name", default='mvtec', type=str, choices=['mvtec', 'visa', 'real-iad'])
    parser.add_argument("--model", default="adit/adit_base", type=str)
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--checkpoint", default="adit_ckpts/adit_base.pt", type=str)
    parser.add_argument(
        "--use_huggingface", type=parse_bool, nargs="?", const=True,
        default=False, metavar="{true,false}",
        help="Download ADiT weights from Hugging Face and ignore --checkpoint (default: false).",
    )
    parser.add_argument("--save_root", default="output_recon_seq", type=str)

    args = parser.parse_args()
    if args.use_huggingface and args.model not in HF_MODEL_REPOS:
        parser.error(
            "--use_huggingface only supports: " + ", ".join(HF_MODEL_REPOS)
        )
    save_root = args.save_root
    os.makedirs(save_root, exist_ok=True)

    vis_root = os.path.join(save_root, 'vis', args.dataset_name)
    checkpoint_root = os.path.join(save_root, 'ckpt', args.dataset_name)

    os.makedirs(vis_root, exist_ok=True)
    os.makedirs(checkpoint_root, exist_ok=True)

    logger = create_logger(os.path.join(save_root, 'recon.log'))
    print_fn = logger.info

    device = torch.device("cuda")
    model = get_model(model=args.model)

    if args.use_huggingface:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        repo_id = HF_MODEL_REPOS[args.model]
        print_fn(f"Loading weights from {repo_id}; --checkpoint is ignored.")
        checkpoint_path = hf_hub_download(
            repo_id=repo_id,
            filename="model.safetensors",
        )
        state_dict = load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(args.checkpoint)

    if 'student_model' in state_dict:
        res = model.load_state_dict(state_dict['student_model'])
    else:
        res = model.load_state_dict(state_dict)
        
    model.model_name = os.path.basename(args.model)
    model.to(device)
    model.eval()

    dataset_name = args.dataset_name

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
    elif dataset_name == 'real-iad':
        item_list = [
            'audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
            'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
            'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
            'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'u_block', 'usb',
            'usb_adaptor', 'vcpill', 'wooden_beads', 'woodstick', 'zipper'
        ]
    else:
        raise NotImplementedError("Only supports ['mvtec', 'visa', 'real-iad']")


    for item_i, item in enumerate(item_list):

        train_recon_seq(
            item_name = item,
            item_index = item_i,
            encoder = model,
            image_size = args.image_size,
            dataset_name = args.dataset_name,
            data_path = os.path.join(args.data_root, args.dataset_name),
            device = device,
            num_workers = 4,
            print_fn = print_fn,
            batch_size= args.batch_size,
            ckpt_root= checkpoint_root,
            evaluation_on_gpu=True,
        )

    print_fn('Training completed')

    test_recon_seq(
        item_list = item_list,
        encoder = model,
        image_size = args.image_size,
        dataset_name = args.dataset_name,
        data_path = os.path.join(args.data_root, args.dataset_name),
        device = device,
        num_workers = 4,
        print_fn = print_fn,
        batch_size= args.batch_size,
        ckpt_root= checkpoint_root,
        vis_root= vis_root,
        evaluation_on_gpu=True
    )

