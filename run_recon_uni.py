import os
import argparse
import torch
import numpy as np
from models import get_model
from detect.utils.custom_logger import create_logger
from detect.recon import train_recon_uni, test_recon_uni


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
    parser = argparse.ArgumentParser(description="Evaluation multi-class reconstruction.")
    parser.add_argument("--data_root", default='data', type=str)
    parser.add_argument("--dataset_name", default='mvtec', type=str, choices=['mvtec', 'visa', 'real-iad'])
    parser.add_argument("--model", default="adit/adit_large", type=str)
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--checkpoint", default="adit_ckpts/adit_large.pt", type=str)
    parser.add_argument(
        "--use_huggingface", type=parse_bool, nargs="?", const=True,
        default=False, metavar="{true,false}",
        help="Download ADiT weights from Hugging Face and ignore --checkpoint (default: false).",
    )
    parser.add_argument("--save_root", default="output_recon_uni", type=str)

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
    
    if args.dataset_name in ['mvtec', 'visa']:
        total_iters = 40000
        evaluation_pre_step = 5000
    elif args.dataset_name in ['real-iad']:
        total_iters = 100000
        evaluation_pre_step = 10000
    else:
        raise NotImplementedError('Unsupported dataset type')

    print_fn(f'Total_iters: {total_iters}')

    train_recon_uni(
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
        total_iters=total_iters,
        evaluation_pre_step=evaluation_pre_step
    )
    print_fn('Training completed')

    test_recon_uni(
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

