nsys profile --force-overwrite true --trace=cuda,nvtx \
  -o ./tinycuda_benchmark \
  python scripts/benchmark_network.py  --warmup 10 --n_run 100