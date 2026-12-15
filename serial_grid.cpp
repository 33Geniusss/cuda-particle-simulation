// 优化前的网格算法，单线程 CPU 版。只依赖同目录的 common.h。
// g++ -std=c++17 -O2 serial_grid.cpp -o serial_grid.exe
// ./serial_grid.exe -n 1000 -s 1 -o trajectory.txt
#include "common.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
struct Position {
    double x, y;
};

// 与优化前的 gpu.cu 一致，边长约为 0.03，留一点浮点舍入余量。
constexpr double width = 3 * cutoff * (1.0 + 1e-12);
constexpr double inv_width = 1.0 / width;
int side;   // 每行的格子数
int cells;  // 格子总数

std::vector<int> counts;          // counts[c] 是格子 c 的粒子数
std::vector<int> offsets;         // 格子 c 占用 [offsets[c], offsets[c+1])
std::vector<int> ids;             // ids[k] 是重排后第 k 个粒子的原始下标
std::vector<Position> positions;  // 按格子排列的本步起始位置快照

int cell_of(double x, double y) {
    int col = std::min(int(x * inv_width), side - 1);
    int row = std::min(int(y * inv_width), side - 1);
    return row * side + col;
}
} // namespace

void init_simulation(particle_t*, int n, double size) {
    side = int(size * inv_width) + 1;
    cells = side * side;
    counts.resize(cells);
    offsets.resize(cells + 1);
    ids.resize(n);
    positions.resize(n);
}

void simulate_one_step(particle_t* parts, int n, double size) {
    // 1. 每个时间步都从原始粒子数组开始，重新统计每格有多少粒子。
    for (int c = 0; c < cells; ++c) {
        counts[c] = 0;
    }
    for (int i = 0; i < n; ++i) {
        int c = cell_of(parts[i].x, parts[i].y);
        ++counts[c];
    }

    // 2. 排他前缀和。例如 counts = [2,3,1,2]，offsets = [0,2,5,6,8]。
    offsets[0] = 0;
    for (int c = 0; c < cells; ++c) {
        offsets[c + 1] = offsets[c] + counts[c];
    }

    // 3. 复用 counts，清零后表示每格已经写入了多少粒子。
    for (int c = 0; c < cells; ++c) {
        counts[c] = 0;
    }
    for (int i = 0; i < n; ++i) {
        int c = cell_of(parts[i].x, parts[i].y);
        int slot = offsets[c] + counts[c];
        ++counts[c];
        positions[slot] = {parts[i].x, parts[i].y};
        ids[slot] = i;
    }

    // 4. 按网格顺序逐个计算受力。邻居始终从快照读取，避免读到已更新的位置。
    for (int k = 0; k < n; ++k) {
        Position p = positions[k];
        int col = std::min(int(p.x * inv_width), side - 1);
        int row = std::min(int(p.y * inv_width), side - 1);
        double ax = 0.0, ay = 0.0;

        // 九宫格最多三行。每行相邻的格子在 positions 中连成一个区间。
        for (int y = std::max(0, row - 1); y <= std::min(side - 1, row + 1); ++y) {
            int first = y * side + std::max(0, col - 1);
            int last  = y * side + std::min(side - 1, col + 1);
            for (int j = offsets[first]; j < offsets[last + 1]; ++j) {
                double dx = positions[j].x - p.x;
                double dy = positions[j].y - p.y;
                double r2 = dx * dx + dy * dy;
                if (r2 > cutoff * cutoff) continue;

                r2 = std::max(r2, min_r * min_r);
                double coef = (1.0 - cutoff / std::sqrt(r2)) / r2 / mass;
                ax += coef * dx;
                ay += coef * dy;
            }
        }

        // 5. 通过原始下标写回。先更新速度，再用新速度更新位置。
        particle_t& out = parts[ids[k]];
        out.ax = ax;
        out.ay = ay;
        out.vx += ax * dt;
        out.vy += ay * dt;
        out.x += out.vx * dt;
        out.y += out.vy * dt;

        // 单步内可能撞墙多次，因此沿用原版的 while 循环。
        while (out.x < 0 || out.x > size) {
            out.x = out.x < 0 ? -out.x : 2 * size - out.x;
            out.vx = -out.vx;
        }
        while (out.y < 0 || out.y > size) {
            out.y = out.y < 0 ? -out.y : 2 * size - out.y;
            out.vy = -out.vy;
        }
    }
}

void clear_simulation() {
    counts.clear();
    offsets.clear();
    ids.clear();
    positions.clear();
}

// 以下是运行入口。沿用课程主程序的初始位置、随机速度与输出顺序。
void init_particles(particle_t* parts, int n, double size, int seed) {
    std::mt19937 gen(seed ? seed : std::random_device{}());
    int sx = int(std::ceil(std::sqrt(double(n))));
    int sy = 1 + (n - 1) / sx;
    std::vector<int> shuffle(n);
    for (int i = 0; i < n; ++i) shuffle[i] = i;

    std::uniform_real_distribution<float> velocity(-1.0f, 1.0f);
    for (int i = 0; i < n; ++i) {
        std::uniform_int_distribution<int> pick(0, n - i - 1);
        int j = pick(gen);
        int k = shuffle[j];
        shuffle[j] = shuffle[n - i - 1];
        parts[i].x = size * (1.0 + k % sx) / (1 + sx);
        parts[i].y = size * (1.0 + k / sx) / (1 + sy);
        parts[i].vx = velocity(gen);
        parts[i].vy = velocity(gen);
    }
}

int main(int argc, char** argv) {
    int n = 1000, seed = 1;
    std::string filename;
    const char* usage = "serial_grid [-n particles] [-s seed] [-o trajectory.txt]\n";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h") { std::cout << usage; return 0; }
        if (i + 1 == argc) { std::cerr << usage; return 1; }
        std::string value = argv[++i];
        if (arg == "-o") {
            filename = value;
        } else if (arg == "-n" || arg == "-s") {
            int& number = (arg == "-n") ? n : seed;
            const char* end = value.data() + value.size();
            auto result = std::from_chars(value.data(), end, number);
            if (result.ec != std::errc{} || result.ptr != end || n <= 0) {
                std::cerr << usage;
                return 1;
            }
        } else {
            std::cerr << usage;
            return 1;
        }
    }

    double size = std::sqrt(density * n);
    std::vector<particle_t> parts(n);
    init_particles(parts.data(), n, size, seed);
    std::ofstream output;
    if (!filename.empty()) {
        output.open(filename);
        if (!output) { std::cerr << "Cannot open " << filename << '\n'; return 1; }
        output << n << ' ' << size << '\n';
    }

    auto start = std::chrono::steady_clock::now();
    init_simulation(parts.data(), n, size);
    for (int step = 0; step < nsteps; ++step) {
        simulate_one_step(parts.data(), n, size);
        if (output.is_open() && step % savefreq == 0) {
            for (int i = 0; i < n; ++i) {
                output << parts[i].x << ' ' << parts[i].y << '\n';
            }
            output << '\n';
        }
    }
    clear_simulation();
    if (output.is_open()) {
        output.close();
        if (!output) { std::cerr << "Cannot write " << filename << '\n'; return 1; }
    }
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "Simulation Time = " << elapsed.count() << " seconds for " << n << " particles.\n";
    return 0;
}
