#include "common.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int threads = 256;
constexpr double cell_width = 4.0 * cutoff;
constexpr double inv_width = 1.0 / cell_width;

struct State {
    double2 p, v;
};

struct CellRank {
    int cell, rank;
};

int side, cells;
bool first_step;
int *counts = nullptr, *offsets = nullptr;
int *original_to_slot = nullptr, *old_to_new = nullptr;
CellRank* ranks = nullptr;
State* state = nullptr;
double2 *positions = nullptr, *velocities = nullptr, *accelerations = nullptr;
void* scan_storage = nullptr;
size_t scan_bytes = 0;

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

__device__ __forceinline__ CellRank reserve_slot(double2 p, int s, int* count) {
    int x = min(int(p.x * inv_width), s - 1);
    int y = min(int(p.y * inv_width), s - 1);
    int c = y * s + x;
    // Save the old count so packing needs no second atomic operation.
    return {c, atomicAdd(count + c, 1)};
}

__global__ void initialize(const particle_t* parts, int n, int s, State* current,
                           int* map, int* count, CellRank* rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double2 p = make_double2(parts[i].x, parts[i].y);
    current[i] = {p, make_double2(parts[i].vx, parts[i].vy)};
    map[i] = i;
    rank[i] = reserve_slot(p, s, count);
}

// Read last step's spatial order. Nearby particles usually stay nearby, but
// every destination is recomputed, even for jumps across multiple cells.
__global__ void pack(const State* __restrict__ current, int n, const CellRank* __restrict__ rank,
                     const int* __restrict__ offset, int* __restrict__ perm,
                     double2* __restrict__ pos, double2* __restrict__ vel) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    CellRank r = rank[i];
    int j = offset[r.cell] + r.rank;
    pos[j] = current[i].p;
    vel[j] = current[i].v;
    perm[i] = j;
}

// Use exactly the same arithmetic in both layouts, including reflection.
__device__ __forceinline__ void advance(double& x, double& v, double a, double size) {
    v = __fma_rn(a, dt, v);
    x = __fma_rn(v, dt, x);
    while (x < 0 || x > size) {
        x = x < 0 ? -x : 2 * size - x;
        v = -v;
    }
}

__global__ void evolve(State* __restrict__ current, int n, int s, double size,
                       const int* __restrict__ offset, const double2* __restrict__ pos,
                       const double2* __restrict__ vel, double2* __restrict__ acc,
                       int* count, CellRank* rank) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    double2 p = pos[k];
    // Intersect the cutoff square with the grid. Round the box outwards
    // conservatively, then test the true squared radius in double precision.
    constexpr double margin = cutoff * (1.0 + 1e-10);
    int left = max(0, int((p.x - margin) * inv_width));
    int right = min(s - 1, int((p.x + margin) * inv_width));
    int low = max(0, int((p.y - margin) * inv_width));
    int high = min(s - 1, int((p.y + margin) * inv_width));
    double ax = 0, ay = 0;
    for (int y = low; y <= high; ++y) {
        int begin = offset[y * s + left];
        int end = offset[y * s + right + 1];
        for (int j = begin; j < end; ++j) {
            double2 q = pos[j];
            double dx = q.x - p.x, dy = q.y - p.y;
            double r2 = dx * dx + dy * dy;
            if (r2 > cutoff * cutoff || r2 == 0.0) continue;
            r2 = fmax(r2, min_r * min_r);
            double coef = (1 - cutoff / sqrt(r2)) / r2 / mass;
            ax += coef * dx;
            ay += coef * dy;
        }
    }
    double2 v = vel[k];
    advance(p.x, v.x, ax, size);
    advance(p.y, v.y, ay, size);
    current[k] = {p, v};
    acc[k] = make_double2(ax, ay);
    rank[k] = reserve_slot(p, s, count);
}

// Keep the driver array current on EVERY step. Gather only the acceleration
// (16 bytes) and repeat the cheap integration to avoid a random 48-byte load.
__global__ void publish(particle_t* __restrict__ parts, int n, double size,
                        int* __restrict__ map, const int* __restrict__ perm,
                        const double2* __restrict__ acc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = perm[map[i]];
    map[i] = k;
    double2 a = acc[k];
    particle_t out = parts[i];
    out.ax = a.x;
    out.ay = a.y;
    advance(out.x, out.vx, a.x, size);
    advance(out.y, out.vy, a.y, size);
    parts[i] = out;
}
} // namespace

void init_simulation(particle_t*, int n, double size) {
    clear_simulation();
    first_step = true;
    if (n <= 0) return;
    side = int(size * inv_width) + 1;
    cells = side * side;
    check(cudaMalloc(&counts, (cells + 1) * sizeof(int)));
    check(cudaMalloc(&offsets, (cells + 1) * sizeof(int)));
    check(cudaMalloc(&state, n * sizeof(State)));
    check(cudaMalloc(&ranks, n * sizeof(CellRank)));
    check(cudaMalloc(&original_to_slot, n * sizeof(int)));
    check(cudaMalloc(&old_to_new, n * sizeof(int)));
    check(cudaMalloc(&positions, n * sizeof(double2)));
    check(cudaMalloc(&velocities, n * sizeof(double2)));
    check(cudaMalloc(&accelerations, n * sizeof(double2)));
    check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, counts, offsets, cells + 1));
    check(cudaMalloc(&scan_storage, scan_bytes));
}

void simulate_one_step(particle_t* parts, int n, double size) {
    if (n <= 0) return;
    int blocks = (n + threads - 1) / threads;
    if (first_step) {
        check(cudaMemsetAsync(counts, 0, (cells + 1) * sizeof(int)));
        initialize<<<blocks, threads>>>(parts, n, side, state, original_to_slot, counts, ranks);
        first_step = false;
    }
    // One stream orders snapshot creation, evolution and original-order output.
    // evolve also builds the histogram and ranks for the next step.
    check(cub::DeviceScan::ExclusiveSum(scan_storage, scan_bytes, counts, offsets, cells + 1));
    check(cudaMemsetAsync(counts, 0, (cells + 1) * sizeof(int)));
    pack<<<blocks, threads>>>(state, n, ranks, offsets, old_to_new, positions, velocities);
    evolve<<<blocks, threads>>>(state, n, side, size, offsets, positions, velocities,
                                accelerations, counts, ranks);
    publish<<<blocks, threads>>>(parts, n, size, original_to_slot, old_to_new, accelerations);
    check(cudaGetLastError());
}

void clear_simulation() {
    check(cudaFree(counts)); check(cudaFree(offsets));
    check(cudaFree(original_to_slot)); check(cudaFree(old_to_new));
    check(cudaFree(positions)); check(cudaFree(velocities)); check(cudaFree(accelerations));
    check(cudaFree(state)); check(cudaFree(ranks)); check(cudaFree(scan_storage));
    counts = offsets = original_to_slot = old_to_new = nullptr;
    positions = velocities = accelerations = nullptr;
    state = nullptr;
    ranks = nullptr;
    scan_storage = nullptr;
    scan_bytes = 0;
}
