#!/usr/bin/env python3

import argparse
import time

import torch
import tinycudann as tcnn


def build_network(input_dims: int, output_dims: int) -> tcnn.Network:
    # No encoding: use Network directly.
    return tcnn.Network(
        n_input_dims=input_dims,
        n_output_dims=output_dims,
        network_config={
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "None",
            "n_neurons": 64,
            "n_hidden_layers": 2,
        },
    ).cuda()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tiny-cuda-nn network.")
    parser.add_argument("--warmup", type=int, default=20, help="Number of warmup iterations.")
    parser.add_argument("--n_run", type=int, default=100, help="Number of benchmark iterations.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark.")

    batch_size = 800 * 800 * 8
    feature_dim = 64

    net = build_network(input_dims=feature_dim, output_dims=feature_dim)
    x = torch.randn(batch_size, feature_dim, device="cuda", dtype=torch.float32)

    # Warmup loop.
    for _ in range(args.warmup):
        _ = net(x)
    torch.cuda.synchronize()

    # Timed benchmark loop.
    start = time.perf_counter()
    for i in range(args.n_run):
        torch.cuda.nvtx.range_push(f"iter_{i}")
        _ = net(x)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    elapsed_s = time.perf_counter() - start

    avg_ms = (elapsed_s / args.n_run) * 1000.0
    print(f"Input shape: ({batch_size}, {feature_dim})")
    print(f"Warmup iterations: {args.warmup}")
    print(f"Benchmark iterations: {args.n_run}")
    print(f"Total time: {elapsed_s:.6f} s")
    print(f"Average per iteration: {avg_ms:.6f} ms")


if __name__ == "__main__":
    main()
