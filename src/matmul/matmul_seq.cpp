#include <cstring>
#include <cstdlib>
#include "common.h"

using namespace common;

// Chay mat nhan ma tran theo cach tuan tu, khong dung OpenMP
void matmul_ijk(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum += A[i * n + k] * B[k * n + j]; 
            }
            C[i * n + j] = sum;
        }
    }
}

// thu tu ikj: giu co dinh hang i cua A cho ca vong k
void matmul_ikj(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0;
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double a = A[i * n + k];
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

// thu tu kij: giu co dinh hang k cua B cho ca vong i
void matmul_kij(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0;
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < n; i++) {
            double a = A[i * n + k];
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

// dung block de tang toc do cache
void matmul_tile(int n, int bs, const double* A, const double* B, double* C) {
    for (int i = 0; i < n * n; i++) C[i] = 0.0;
    for (int ii = 0; ii < n; ii += bs) {
        int i_end = std::min(ii + bs, n);
        for (int kk = 0; kk < n; kk += bs) {
            int k_end = std::min(kk + bs, n);
            for (int jj = 0; jj < n; jj += bs) {
                int j_end = std::min(jj + bs, n);
                for (int i = ii; i < i_end; i++) {
                    for (int k = kk; k < k_end; k++) {
                        double a = A[i * n + k];
                        #pragma omp simd
                        for (int j = jj; j < j_end; j++) {
                            C[i * n + j] += a * B[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    int n = 512, block = 64, runs = 5, warm = 1;
    bool check = false;
    std::string order = "ijk";
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-order") == 0 && i + 1 < argc) order = argv[++i];
        else if (strcmp(argv[i], "-block") == 0 && i + 1 < argc) block = atoi(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
        else if (strcmp(argv[i], "-check") == 0) check = true;
    }
    if (order != "ijk" && order != "ikj" && order != "kij" && order != "tile") {
        std::cout << "Loi: -order phai la ijk, ikj, kij hoac tile\n";
        return 1;
    }
    if (block <= 0) block = n;

    std::vector<double> A, B, C((size_t)n * n);
    init_data(A, (size_t)n * n, SEED_MAT_A);
    init_data(B, (size_t)n * n, SEED_MAT_B);

#ifdef NO_VEC
    std::string vec = "_novec";
#else
    std::string vec = "_simd";
#endif

    for (int run = 1 - warm; run <= runs; run++) {
        double t0 = wall_time_sec();
        if (order == "ijk") matmul_ijk(n, A.data(), B.data(), C.data());
        else if (order == "ikj") matmul_ikj(n, A.data(), B.data(), C.data());
        else if (order == "kij") matmul_kij(n, A.data(), B.data(), C.data());
        else matmul_tile(n, block, A.data(), B.data(), C.data());
        double t = wall_time_sec() - t0;

        if (run < 1) continue;
        RunRecord r;
        r.prog = "matmul_seq";
        r.variant = order + vec;
        r.n = n;
        r.block = (order == "tile") ? block : 0;
        r.run = run;
        r.comp_sec = t;
        r.total_sec = t;
        r.checksum = compute_checksum(C);
        print_run_summary(r);
        printf("   GFLOP/s = %.3f\n", 2.0 * n * (double)n * n / t / 1e9);
        append_output_csv(r, csv);
    }

    if (check) {
        std::vector<double> ref((size_t)n * n);
        matmul_ijk(n, A.data(), B.data(), ref.data());
        double err = relative_error(compute_checksum(C), compute_checksum(ref));
        printf("KIEM TRA: %s (lech = %.3e)\n", err < 1e-12 ? "OK" : "SAI", err);
        if (err >= 1e-12) return 2;
    }
    return 0;
}
