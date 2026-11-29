
#include <mpi.h>
#include <omp.h>
#include <cstring>
#include <cstdlib>
#include "common.h"
#include "timing.h"
#include "cannon_grid.h"

using namespace common;

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        printf("Loi: MPI khong ho tro MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int n = 512, block = 64, runs = 5, warm = 1, threads = 2, chunk = 0;
    bool check = false, print = false;
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-block") == 0 && i + 1 < argc) block = atoi(argv[++i]);
        else if (strcmp(argv[i], "-threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-chunk") == 0 && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
        else if (strcmp(argv[i], "-check") == 0) check = true;
        else if (strcmp(argv[i], "-print") == 0) print = true;
    }

    omp_set_num_threads(threads);  

    CannonGrid g;
    if (!grid_create(g, n)) {
        MPI_Finalize();
        return 1;
    }

    std::vector<double> A, B, C;
    if (g.rank == 0) {
        init_data(A, (size_t)n * n, SEED_MAT_A);
        init_data(B, (size_t)n * n, SEED_MAT_B);
    }
    std::vector<double> a, b, c;   // khoi cuc bo

     //  1 lan warm-up, ko ghi ket qua
    for (int run = 1 - warm; run <= runs; run++) {
        MPI_Barrier(g.comm);
        double t0 = MPI_Wtime();
        grid_scatter(g, A, a);
        grid_scatter(g, B, b);
        double t_scatter = MPI_Wtime() - t0;
        c.assign(a.size(), 0.0);

        if (print && run == 1) {
            grid_print_blocks(g, a, "A");
            grid_print_blocks(g, b, "B");
        }

        // 2 bo dem cho moi ma tran: *_cur dang dung de nhan, *_nxt dang nhan khoi cua buoc sau
        int count = g.nb * g.nb;
        std::vector<double> a_next(count), b_next(count);
        double* a_cur = a.data();
        double* b_cur = b.data();
        double* a_nxt = a_next.data();
        double* b_nxt = b_next.data();

        // thuat toan Cannon 
        MPI_Barrier(g.comm);
        PhaseTimer timer;
        timer.start();

        grid_align(g, a, b);
        timer.stop_comm();

        for (int s = 0; s < g.q; s++) {
            MPI_Request req[4];
            bool more = (s < g.q - 1);   

            if (more) {
                MPI_Irecv(a_nxt, count, MPI_DOUBLE, g.right, 1, g.comm, &req[0]);
                MPI_Irecv(b_nxt, count, MPI_DOUBLE, g.down, 2, g.comm, &req[1]);
                MPI_Isend(a_cur, count, MPI_DOUBLE, g.left, 1, g.comm, &req[2]);
                MPI_Isend(b_cur, count, MPI_DOUBLE, g.up, 2, g.comm, &req[3]);
                timer.stop_comm();
            }
            int step = (chunk > 0) ? chunk : g.nb;
            for (int r0 = 0; r0 < g.nb; r0 += step) {
                int r1 = std::min(r0 + step, g.nb);
                block_mul_add(g.nb, r0, r1, a_cur, b_cur, c.data(), block);
                if (more && chunk > 0) {
                    int done = 0;
                    MPI_Testall(4, req, &done, MPI_STATUSES_IGNORE);
                }
            }
            timer.stop_comp();

            if (more) {
                MPI_Waitall(4, req, MPI_STATUSES_IGNORE);   // request da xong thi Waitall tra ve ngay
                std::swap(a_cur, a_nxt);   // doi con tro, khong copy du lieu
                std::swap(b_cur, b_nxt);
                timer.stop_comm();
            }
        }
        double t_total = timer.total();

        // gom ket qua
        MPI_Barrier(g.comm);
        t0 = MPI_Wtime();
        grid_gather(g, c, C);
        double t_gather = MPI_Wtime() - t0;

        // lay thoi gian lon nhat giua cac tien trinh
        RunRecord r;
        r.prog = "cannon_hybrid_nb";
        r.variant = "nonblocking";
        r.n = n;
        r.procs = g.p;
        r.threads = threads;
        r.block = block;
        r.chunk = chunk;
        r.run = run;
        r.init_sec = max_over_procs(t_scatter + t_gather, g.comm);
        r.comp_sec = max_over_procs(timer.comp, g.comm);
        r.comm_sec = max_over_procs(timer.comm, g.comm);
        r.total_sec = max_over_procs(t_total, g.comm);

        if (g.rank == 0 && run >= 1) {
            r.checksum = compute_checksum(C);
            print_run_summary(r);
            printf("   comp + comm = %.6f s, total = %.6f s, lech %.2f%%\n", r.comp_sec + r.comm_sec,
                   r.total_sec, 100.0 * (r.comp_sec + r.comm_sec - r.total_sec) / r.total_sec);
            append_output_csv(r, csv);
        }
    }

    int status = 0;
    if (check && g.rank == 0) {
        if (!check_with_sequential(A, B, C, n)) status = 2;
    }

    grid_free(g);
    MPI_Finalize();
    return status;
}
