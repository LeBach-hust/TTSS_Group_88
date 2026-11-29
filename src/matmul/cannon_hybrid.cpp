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

    int n = 512, block = 64, runs = 5, warm = 1, threads = 2;
    bool check = false, print = false;
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "-block") == 0 && i + 1 < argc) block = atoi(argv[++i]);
        else if (strcmp(argv[i], "-threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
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
    std::vector<double> a, b, c;   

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

        MPI_Barrier(g.comm);
        PhaseTimer timer;
        timer.start();

        grid_align(g, a, b);
        timer.stop_comm();

        for (int s = 0; s < g.q; s++) {
            block_mul_add(g.nb, 0, g.nb, a.data(), b.data(), c.data(), block);
            timer.stop_comp();
            if (s < g.q - 1) {  
                grid_shift(g, a, b);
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
        r.prog = "cannon_hybrid";
        r.variant = "blocking";
        r.n = n;
        r.procs = g.p;
        r.threads = threads;
        r.block = block;
        r.run = run;
        r.init_sec = max_over_procs(t_scatter + t_gather, g.comm);
        r.comp_sec = max_over_procs(timer.comp, g.comm);
        r.comm_sec = max_over_procs(timer.comm, g.comm);
        r.total_sec = max_over_procs(t_total, g.comm);

        if (g.rank == 0 && run >= 1) {
            r.checksum = compute_checksum(C);
            print_run_summary(r);
            printf("comp + comm = %.6f s, total = %.6f s, lech %.2f%%\n", r.comp_sec + r.comm_sec,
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
