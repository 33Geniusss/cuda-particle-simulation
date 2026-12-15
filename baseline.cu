#include "common.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// Override these only when building the archived performance experiments.
#ifndef BIN_FACTOR
#define BIN_FACTOR 3
#endif
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

namespace {
int side, cells;
double inv_width;
int *counts = nullptr, *offsets = nullptr, *ids = nullptr;
double2* positions = nullptr;
void* scan_storage = nullptr;
size_t scan_bytes = 0;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

__device__ int cell_of(double x, double y, double inv, int s) {
    int bx = min(static_cast<int>(x * inv), s - 1);
    int by = min(static_cast<int>(y * inv), s - 1);
    return by * s + bx;
}

__global__ void count_particles(const particle_t* parts, int n, int* count,
                                double inv, int s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(count + cell_of(parts[i].x, parts[i].y, inv, s), 1);
}

__global__ void scatter_particles(const particle_t* parts, int n, int* cursor,
                                  const int* offset, int* index, double2* pos,
                                  double inv, int s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double2 xy = make_double2(parts[i].x, parts[i].y);
    int c = cell_of(xy.x, xy.y, inv, s);
    int slot = offset[c] + atomicAdd(cursor + c, 1);
    pos[slot] = xy;
    index[slot] = i;
}

__global__ void force_and_move(particle_t* parts, int n, const int* offset,
                                const int* index, const double2* pos,
                                double inv, int s, double size) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    double2 p = pos[k];
    int bx = min(static_cast<int>(p.x * inv), s - 1);
    int by = min(static_cast<int>(p.y * inv), s - 1);
    double ax = 0, ay = 0;
    for (int y = max(0, by - 1); y <= min(s - 1, by + 1); ++y) {
        int first = y * s + max(0, bx - 1);
        int last = y * s + min(s - 1, bx + 1) + 1;
        for (int j = offset[first]; j < offset[last]; ++j) {
            double2 q = pos[j];
            double dx = q.x - p.x, dy = q.y - p.y;
            double r2 = dx * dx + dy * dy;
            if (r2 > cutoff * cutoff) continue;
            r2 = fmax(r2, min_r * min_r);
            double coef = (1 - cutoff / sqrt(r2)) / r2 / mass;
            ax += coef * dx;
            ay += coef * dy;
        }
    }
    int id = index[k];
    particle_t out = parts[id];
    out.ax = ax; out.ay = ay;
    out.vx += ax * dt; out.vy += ay * dt;
    out.x += out.vx * dt; out.y += out.vy * dt;
    while (out.x < 0 || out.x > size) {
        out.x = out.x < 0 ? -out.x : 2 * size - out.x;
        out.vx = -out.vx;
    }
    while (out.y < 0 || out.y > size) {
        out.y = out.y < 0 ? -out.y : 2 * size - out.y;
        out.vy = -out.vy;
    }
    parts[id] = out;
}
} // namespace

void init_simulation(particle_t*, int n, double size) {
    clear_simulation();
    // A slightly wider cell protects exact-cutoff cases from boundary rounding.
    double width = cutoff * BIN_FACTOR * (1.0 + 1e-12);
    inv_width = 1.0 / width;
    side = static_cast<int>(size * inv_width) + 1;
    cells = side * side;
    check(cudaMalloc(&counts, (cells + 1) * sizeof(int)));
    check(cudaMalloc(&offsets, (cells + 1) * sizeof(int)));
    check(cudaMalloc(&ids, (n > 0 ? n : 1) * sizeof(int)));
    check(cudaMalloc(&positions, (n > 0 ? n : 1) * sizeof(double2)));
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, counts, offsets, cells + 1));
    check(cudaMalloc(&scan_storage, scan_bytes));
}

void simulate_one_step(particle_t* parts, int n, double size) {
    if (n <= 0) return;
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    check(cudaMemsetAsync(counts, 0, (cells + 1) * sizeof(int)));
    count_particles<<<blocks, BLOCK_SIZE>>>(parts, n, counts, inv_width, side);
    check(cub::DeviceScan::ExclusiveSum(scan_storage, scan_bytes, counts, offsets, cells + 1));
    check(cudaMemsetAsync(counts, 0, (cells + 1) * sizeof(int)));
    scatter_particles<<<blocks, BLOCK_SIZE>>>(parts, n, counts, offsets, ids, positions, inv_width, side);
    // All neighbor reads use the completed immutable position snapshot. Each
    // thread owns a unique original ID, so integration can share this kernel.
    force_and_move<<<blocks, BLOCK_SIZE>>>(parts, n, offsets, ids, positions, inv_width, side, size);
    check(cudaGetLastError());
}

void clear_simulation() {
    check(cudaFree(counts)); check(cudaFree(offsets));
    check(cudaFree(ids)); check(cudaFree(positions)); check(cudaFree(scan_storage));
    counts = offsets = ids = nullptr;
    positions = nullptr; scan_storage = nullptr; scan_bytes = 0;
}
