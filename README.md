# CUDA Particle Simulation

A 2D simulator for particles with short-range repulsive forces. On one NVIDIA V100, the optimized solver ran **3.46× faster** than the original CUDA grid solver for 2 million particles over 1,000 steps (4.826 s → 1.395 s, median of five runs per version, seed 1, CUDA 11.7, no trajectory output).

[`gpu.cu`](gpu.cu) reuses the rank returned by `atomicAdd`, preserves spatial order across steps, and counts particles for the next step during integration. Each particle checks at most four cells instead of nine. An ID map keeps output in the original particle order.

## Run

Build with the CUDA toolkit and CUB. Change `sm_70` to match your GPU.

```sh
nvcc -O3 -std=c++14 -arch=sm_70 main.cu gpu.cu -o gpu
nvcc -O3 -std=c++14 -arch=sm_70 main.cu baseline.cu -o baseline
./gpu -n 2000000 -s 1
./baseline -n 2000000 -s 1
```

## Visualize

Download [ParticleLab.html](ParticleLab.html) and open it locally. Click a particle and switch between the two search methods to compare candidate cells and neighbors. The built-in demo runs in the browser without a GPU.

To replay your own trajectory, choose **导入轨迹** (Import) and select the output of either command below.

```sh
./gpu -n 1000 -s 1 -o gpu.txt
g++ -O2 -std=c++17 serial_grid.cpp -o serial && ./serial -n 1000 -s 1 -o cpu.txt
```

The driver and particle model come from [Georgia Tech CSE 6230](https://github.com/gt-cse6230/project3), based on UC Berkeley CS 267. OpenAI Codex assisted with optimization, testing, and the viewer.
