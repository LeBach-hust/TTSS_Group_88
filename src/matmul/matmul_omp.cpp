#include <omp.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "common.h"

using namespace common;

// Chay mat nhan ma tran theo cach tuan tu, khong dung OpenMP
void matmul_ijk(int n, const double* A, const double* B, double* C) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) sum += A[i * n + k] * B[k * n + j];
            C[i * n + j] = sum;
        }
}

// Phan hoach 1D theo hang: moi luong tinh lam viec tren 1 hang cua C
void matmul_row(int n, const double* A, const double* B, double* C) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) C[i * n + j] = 0.0;
        for (int k = 0; k < n; k++) {
            double a = A[i * n + k];
            #pragma omp simd
            for (int j = 0; j < n; j++) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

// Phan hoach 1D theo dai hang o: so don vi cong viec = n / bs, moi luong tinh tron 1 hang o C(ii, jj)
void matmul_tile1d(int n, int bs, const double* A, const double* B, double* C) {
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < n; ii += bs) {
        int i_end = std::min(ii + bs, n);
        for (int i = ii; i < i_end; i++)
            for (int j = 0; j < n; j++) C[i * n + j] = 0.0;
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

// Phan hoach 2D: moi luong tinh lam viec tren 1 hang o C(ii, jj)
void matmul_tile2d(int n, int bs, const double* A, const double* B, double* C) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < n; ii += bs) {
        for (int jj = 0; jj < n; jj += bs) {
            int i_end = std::min(ii + bs, n);
            int j_end = std::min(jj + bs, n);
            for (int i = ii; i < i_end; i++)
                for (int j = jj; j < j_end; j++) C[i * n + j] = 0.0;
            for (int kk = 0; kk < n; kk += bs) {
                int k_end = std::min(kk + bs, n);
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
    int n = 512, block = 64, runs = 5, warm = 1, threads = 4;
    bool check = false;
    std::string mode = "tile2d";
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "-block") == 0 && i + 1 < argc) block = atoi(argv[++i]);
        else if (strcmp(argv[i], "-threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
        else if (strcmp(argv[i], "-check") == 0) check = true;
    }
    if (mode != "row" && mode != "tile1d" && mode != "tile2d") {
        std::cout << "Loi: -mode phai la row, tile1d hoac tile2d\n";
        return 1;
    }
    if (block <= 0) block = n;
    omp_set_num_threads(threads);   // dat so luong 1 lan

    std::vector<double> A, B, C((size_t)n * n);
    init_data(A, (size_t)n * n, SEED_MAT_A);
    init_data(B, (size_t)n * n, SEED_MAT_B);

    for (int run = 1 - warm; run <= runs; run++) {
        double t0 = wall_time_sec();
        if (mode == "row") matmul_row(n, A.data(), B.data(), C.data());
        else if (mode == "tile1d") matmul_tile1d(n, block, A.data(), B.data(), C.data());
        else matmul_tile2d(n, block, A.data(), B.data(), C.data());
        double t = wall_time_sec() - t0;

        if (run < 1) continue;
        RunRecord r;
        r.prog = "matmul_omp";
        r.variant = mode;
        r.n = n;
        r.threads = threads;
        r.block = (mode == "row") ? 0 : block;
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
