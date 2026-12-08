import os
os.environ['OMP_NUM_THREADS'] = '4'
import argparse
from omegaconf import OmegaConf
from train.train import train_from_config

def parse_bool(value):
    value = value.lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise argparse.ArgumentTypeError("Expected 'true' or 'false'.")

def parse_checkpoint(value):
    return None if value.lower() in ("null", "none") else value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="ADiT training script")
    parser.add_argument("--config", default="configs/pretrain.yaml", type=str)
    parser.add_argument(
        "--model", type=str, default=argparse.SUPPRESS,
        help="Override the model in the YAML config.",
    )
    parser.add_argument(
        "--resume_interrupted", type=parse_bool, nargs="?", const=True,
        default=argparse.SUPPRESS, metavar="{true,false}",
        help="Override resume_interrupted; defaults to true when used without a value.",
    )
    parser.add_argument(
        "--checkpoint", type=parse_checkpoint, default=argparse.SUPPRESS,
        help="Override the checkpoint path; use 'null' or 'none' to clear it.",
    )
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    # Only explicitly supplied arguments override the YAML values.
    overrides = {key: value for key, value in vars(args).items() if key != "config"}
    config = OmegaConf.merge(config, overrides)
    OmegaConf.resolve(config)
    train_from_config(config)
