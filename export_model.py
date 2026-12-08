import os
import argparse
import torch



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Export final checkpoint.")
    parser.add_argument("--src_ckpt", default="output_finetune/exported_models/exported_last.pt", type=str)
    parser.add_argument("--dst_ckpt", default="adit_base.pt", type=str)
    args = parser.parse_args()

    save_root = os.path.dirname(args.dst_ckpt)
    if save_root != "":
        os.makedirs(save_root, exist_ok=True)

    student_state_dict = torch.load(args.src_ckpt)['student_model']
    torch.save(student_state_dict, args.dst_ckpt)
