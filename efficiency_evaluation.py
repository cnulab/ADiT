import os
import argparse
import time
import torch
import numpy as np
from models import get_model
from torchprofile import profile_macs


def benchmark_cpu(model, image, warmup=200, iters=500):
    times = []
    context = torch.no_grad()
    with torch.inference_mode():
        with context:
            for _ in range(warmup):
                _ = model(image)

            for _ in range(iters):
                start = time.perf_counter()
                _ = model(image)
                end = time.perf_counter()
                times.append((end - start) * 1000.0)

    latency = np.mean(times)
    fps = 1000.0 / latency
    return latency, fps


def benchmark_cuda(model, image, warmup=200, iters=500):
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times = []

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(image)

        torch.cuda.synchronize()

        for _ in range(iters):
            starter.record()
            _ = model(image)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))

    latency = np.mean(times)
    fps = 1000.0 / latency
    return latency, fps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="adit/adit_base", type=str)
    parser.add_argument("--gpu", action='store_true')
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--threads", default=25, type=int)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    if args.gpu:
        device = torch.device("cuda")
        print('Using GPU')
    else:
        device = torch.device("cpu")
        print('Using CPU')

    model = get_model(model=args.model)
    model.eval()
    model.to(device)

    image = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    num_params = sum(param.numel() for param in model.parameters())
    print(f"Params: {num_params / 1e6:.2f} M")

    if args.gpu:
        latency, fps = benchmark_cuda(
            model,
            image,
            warmup=200,
            iters=500,
        )
    else:
        latency, fps = benchmark_cpu(
            model,
            image,
            warmup=200,
            iters=500,
        )
    print(f"Latency: {latency:.2f} ms, FPS: {fps:.2f}")

    with torch.no_grad():
        macs = profile_macs(model, image)
    print(f"FLOPs: {2 * macs / 1e9:.3f} GFLOPs")