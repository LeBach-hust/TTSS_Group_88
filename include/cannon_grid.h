#ifndef CANNON_GRID_H
#define CANNON_GRID_H
#include <mpi.h>
#include "common.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <algorithm>

struct CannonGrid {
    MPI_Comm comm;   // communicator luoi Cartesian
    int p, q;        // so tien trinh, kich thuoc luoi
    int rank;        // rank trong luoi
    int row, col;    // toa do (hang, cot) cua tien trinh
    int left, right, up, down;  // 4 lang gieng
    int n, n_pad, nb;           // kich thuoc that, kich thuoc sau dem, kich thuoc khoi
};

inline bool grid_create(CannonGrid& g, int n) {
    int p, world_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    int q = (int)std::round(std::sqrt((double)p));
    if (q * q != p) {
        if (world_rank == 0) printf("Loi: Cannon can so tien trinh la so chinh phuong (p = %d)\n", p);
        return false;
    }

    int dims[2] = {q, q};
    int periods[2] = {1, 1};   // tuan hoan ca 2 chieu
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g.comm);
    MPI_Comm_rank(g.comm, &g.rank);

    int coords[2];
    MPI_Cart_coords(g.comm, g.rank, 2, coords);
    g.p = p;
    g.q = q;
    g.row = coords[0];
    g.col = coords[1];

    MPI_Cart_shift(g.comm, 1, -1, &g.right, &g.left);
    MPI_Cart_shift(g.comm, 0, -1, &g.down, &g.up);

    // dem 0 neu n khong chia het cho q
    g.n = n;
    g.n_pad = ((n + q - 1) / q) * q;
    g.nb = g.n_pad / q;
    return true;
}

inline void grid_free(CannonGrid& g) {
    MPI_Comm_free(&g.comm);
}
// Rank 0 cat ma tran full (n x n) thanh p khoi, gui khoi (i,j) cho tien trinh (i,j).
// Phan nam ngoai n (phan dem) dien 0.
inline void grid_scatter(const CannonGrid& g, const std::vector<double>& full, std::vector<double>& local) {
    int nb = g.nb;
    int block_size = nb * nb;
    std::vector<double> sendbuf;

    if (g.rank == 0) {
        sendbuf.assign((size_t)block_size * g.p, 0.0);
        for (int r = 0; r < g.p; r++) {
            int c[2];
            MPI_Cart_coords(g.comm, r, 2, c);   // toa do cua tien trinh r
            for (int i = 0; i < nb; i++) {
                for (int j = 0; j < nb; j++) {
                    int gi = c[0] * nb + i;   // chi so hang trong ma tran lon
                    int gj = c[1] * nb + j;   // chi so cot trong ma tran lon
                    if (gi < g.n && gj < g.n) {
                        sendbuf[(size_t)r * block_size + i * nb + j] = full[(size_t)gi * g.n + gj];
                    }
                }
            }
        }
    }

    local.resize(block_size);
    MPI_Scatter(sendbuf.data(), block_size, MPI_DOUBLE,
                local.data(), block_size, MPI_DOUBLE, 0, g.comm);
}

// Gom cac khoi ve rank 0, ghep lai thanh ma tran n x n (bo phan dem)
inline void grid_gather(const CannonGrid& g, const std::vector<double>& local, std::vector<double>& full) {
    int nb = g.nb;
    int block_size = nb * nb;
    std::vector<double> recvbuf;
    if (g.rank == 0) recvbuf.resize((size_t)block_size * g.p);

    MPI_Gather(local.data(), block_size, MPI_DOUBLE,
               recvbuf.data(), block_size, MPI_DOUBLE, 0, g.comm);

    if (g.rank == 0) {
        full.assign((size_t)g.n * g.n, 0.0);
        for (int r = 0; r < g.p; r++) {
            int c[2];
            MPI_Cart_coords(g.comm, r, 2, c);
            for (int i = 0; i < nb; i++) {
                for (int j = 0; j < nb; j++) {
                    int gi = c[0] * nb + i;
                    int gj = c[1] * nb + j;
                    if (gi < g.n && gj < g.n) {
                        full[(size_t)gi * g.n + gj] = recvbuf[(size_t)r * block_size + i * nb + j];
                    }
                }
            }
        }
    }
}

// Can chinh ban dau: hang i cua A dich trai i lan, cot j cua B dich len j lan
inline void grid_align(const CannonGrid& g, std::vector<double>& A, std::vector<double>& B) {
    int count = g.nb * g.nb;
    int src, dst;

    MPI_Cart_shift(g.comm, 1, -g.row, &src, &dst);
    MPI_Sendrecv_replace(A.data(), count, MPI_DOUBLE, dst, 1, src, 1, g.comm, MPI_STATUS_IGNORE);

    MPI_Cart_shift(g.comm, 0, -g.col, &src, &dst);
    MPI_Sendrecv_replace(B.data(), count, MPI_DOUBLE, dst, 2, src, 2, g.comm, MPI_STATUS_IGNORE);
}

// Mot buoc dich: A sang trai 1, B len tren 1
inline void grid_shift(const CannonGrid& g, std::vector<double>& A, std::vector<double>& B) {
    int count = g.nb * g.nb;
    MPI_Sendrecv_replace(A.data(), count, MPI_DOUBLE, g.left, 1, g.right, 1, g.comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv_replace(B.data(), count, MPI_DOUBLE, g.up, 2, g.down, 2, g.comm, MPI_STATUS_IGNORE);
}

inline void block_mul_add(int nb, int r0, int r1, const double* A, const double* B, double* C, int bs) {
    if (bs <= 0) {
        #pragma omp parallel for schedule(static)
        for (int i = r0; i < r1; i++) {
            for (int k = 0; k < nb; k++) {
                double a = A[i * nb + k];
                #pragma omp simd
                for (int j = 0; j < nb; j++) {
                    C[i * nb + j] += a * B[k * nb + j];
                }
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int jj = 0; jj < nb; jj += bs) {
        int j_end = std::min(jj + bs, nb);
        for (int kk = 0; kk < nb; kk += bs) {
            int k_end = std::min(kk + bs, nb);
            for (int i = r0; i < r1; i++) {
                for (int k = kk; k < k_end; k++) {
                    double a = A[i * nb + k];
                    #pragma omp simd
                    for (int j = jj; j < j_end; j++) {
                        C[i * nb + j] += a * B[k * nb + j];
                    }
                }
            }
        }
    }
}
// Gom ve rank 0 roi in de cac dong khong bi lan vao nhau.
inline void grid_print_blocks(const CannonGrid& g, const std::vector<double>& local, const char* name) {
    int block_size = g.nb * g.nb;
    std::vector<double> all;
    if (g.rank == 0) all.resize((size_t)block_size * g.p);
    MPI_Gather(local.data(), block_size, MPI_DOUBLE, all.data(), block_size, MPI_DOUBLE, 0, g.comm);
    if (g.rank != 0) return;

    for (int r = 0; r < g.p; r++) {
        int c[2];
        MPI_Cart_coords(g.comm, r, 2, c);
        printf("Tien trinh %d (%d,%d) - khoi %s:\n", r, c[0], c[1], name);
        for (int i = 0; i < g.nb; i++) {
            for (int j = 0; j < g.nb; j++) printf("%9.4f", all[(size_t)r * block_size + i * g.nb + j]);
            printf("\n");
        }
    }
    fflush(stdout);
}

inline bool check_with_sequential(const std::vector<double>& A, const std::vector<double>& B,
                                  const std::vector<double>& C, int n) {
    std::vector<double> ref((size_t)n * n, 0.0);
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            double a = A[(size_t)i * n + k];
            for (int j = 0; j < n; j++) {
                ref[(size_t)i * n + j] += a * B[(size_t)k * n + j];
            }
        }
    }
    double cs_ref = common::compute_checksum(ref);
    double cs = common::compute_checksum(C);
    double err = common::relative_error(cs, cs_ref);
    bool ok = err < 1e-12;
    printf("KIEM TRA: %s (checksum Cannon = %.17g, tuan tu = %.17g, lech = %.3e)\n",
           ok ? "OK" : "SAI", cs, cs_ref, err);
    fflush(stdout);
    return ok;
}

#endif 

