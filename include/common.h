#ifndef COMMON_H
#define COMMON_H

#include <iostream>
#include <vector>s
#include <random>
#include <cmath>
#include <chrono>
#include <string>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstdint>

namespace common {

// Seed co dinh dung chung cho sinh du lieu vector/ma tran
constexpr uint64_t SEED_VEC_X = 1001ULL;
constexpr uint64_t SEED_VEC_Y = 2002ULL;
constexpr uint64_t SEED_MAT_A = 3003ULL;
constexpr uint64_t SEED_MAT_B = 4004ULL;

// Lay thoi gian thuc (giay) dung cho ban tuan tu / OpenMP
inline double wall_time_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Sinh du lieu voi seed co dinh. Moi phan tu co dang k/1024 (k nguyen trong [-1024, 1024)).
inline void init_data(std::vector<double>& data, size_t total_elements, uint64_t seed) {
    data.resize(total_elements);
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i < total_elements; ++i) {
        int k = static_cast<int>(rng() >> 53) - 1024;   // 11 bit cao -> [-1024, 1023]
        data[i] = k / 1024.0;
    }
}

inline void zero_data(std::vector<double>& data, size_t total_elements) {
    data.assign(total_elements, 0.0);
}

inline double position_weight(size_t i) {
    uint64_t h = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
    return 1.0 + static_cast<double>(h >> 54) / 1024.0;
}

// Tinh checksum = sum_i data[i] * w[i], voi w[i] sinh tu SEED_W.
inline double compute_checksum(const double* data, size_t total_elements) {
    double sum = 0.0;
    for (size_t i = 0; i < total_elements; ++i) {
        sum += data[i] * position_weight(i);
    }
    return sum;
}

inline double compute_checksum(const std::vector<double>& data) {
    return compute_checksum(data.data(), data.size());
}

// Tinh sai so tuong doi giua 2 ket qua
inline double relative_error(double val, double ref) {
    double denom = std::max(std::abs(ref), 1e-15);
    return std::abs(val - ref) / denom;
}

struct RunRecord {
    std::string prog    = "";      
    std::string variant = "std";   
    size_t n            = 0;       
    int procs           = 1;       
    int threads         = 1;       
    int block           = 0;       
    int chunk           = 0;       
    int run             = 1;       
    double init_sec     = 0.0;     
    double comp_sec     = 0.0;     
    double comm_sec     = 0.0;     
    double total_sec    = 0.0;     
    double checksum     = 0.0;     
};

// Ghi ket qua chay vao file CSV
inline bool append_output_csv(const RunRecord& r, const std::string& filepath = "output.csv") {
    if (filepath == "none") return true;
    bool need_header = true;
    {
        std::ifstream fin(filepath, std::ios::ate | std::ios::binary);
        if (fin.is_open() && fin.tellg() > 0) {
            need_header = false;
        }
    }

    std::ofstream fout(filepath, std::ios::app);
    if (!fout.is_open()) {
        std::cerr << "[ERROR] Khong the mo file " << filepath << " de ghi!\n";
        return false;
    }

    if (need_header) {
        fout << "prog,variant,n,procs,threads,block,chunk,run,"
             << "init_sec,comp_sec,comm_sec,total_sec,checksum\n";
    }

    fout << r.prog << ","
         << r.variant << ","
         << r.n << ","
         << r.procs << ","
         << r.threads << ","
         << r.block << ","
         << r.chunk << ","
         << r.run << ","
         << std::fixed << std::setprecision(9)
         << r.init_sec << ","
         << r.comp_sec << ","
         << r.comm_sec << ","
         << r.total_sec << ","
         << std::scientific << std::setprecision(15)
         << r.checksum << "\n";
    return true;
}

// In ra ket qua chay ra console (dung cho dot product va test)
inline void print_run_summary(const RunRecord& r) {
    std::cout << "[" << r.prog << " | " << r.variant << "]"
              << " n=" << r.n
              << " p=" << r.procs
              << " t=" << r.threads
              << " block=" << r.block
              << " chunk=" << r.chunk
              << " run=" << r.run
              << " | init=" << std::fixed << std::setprecision(6) << r.init_sec << "s"
              << " comp=" << r.comp_sec << "s"
              << " comm=" << r.comm_sec << "s"
              << " total=" << r.total_sec << "s"
              << " | checksum=" << std::scientific << std::setprecision(17) << r.checksum
              << std::defaultfloat << "\n";
}

}

#endif 
