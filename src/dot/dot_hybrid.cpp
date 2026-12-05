#include <mpi.h>
#include <omp.h>
#include <cstring>
#include <cstdlib>
#include "common.h"
#include "timing.h"

using namespace common;

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) printf("Loi: MPI khong ho tro MPI_THREAD_FUNNELED\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    long long n = 10000000;
    int runs = 5, warm = 1, threads = 2;
    bool check = false;
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoll(argv[++i]);
        else if (strcmp(argv[i], "-threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
        else if (strcmp(argv[i], "-check") == 0) check = true;
    }

    omp_set_num_threads(threads);

    // so phan tu va vi tri bat dau cua moi tien trinh
    std::vector<int> counts(p), displs(p);
    for (int r = 0; r < p; r++) {
        long long start = n * r / p;
        long long end = n * (r + 1) / p;
        counts[r] = (int)(end - start);
        displs[r] = (int)start;
    }

    std::vector<double> x, y;
    if (rank == 0) {
        init_data(x, n, SEED_VEC_X);
        init_data(y, n, SEED_VEC_Y);
    }
    int m = counts[rank];
    std::vector<double> xl(m + 1), yl(m + 1);   // +1 de khong rong khi m = 0

    double result = 0.0;
    for (int run = 1 - warm; run <= runs; run++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Scatterv(x.data(), counts.data(), displs.data(), MPI_DOUBLE, xl.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(y.data(), counts.data(), displs.data(), MPI_DOUBLE, yl.data(), m, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double t_scatter = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);
        PhaseTimer timer;
        timer.start();
        double local = 0.0;
        const double* px = xl.data();
        const double* py = yl.data();
        #pragma omp parallel for simd reduction(+:local) schedule(static)
        for (int i = 0; i < m; i++) {
            local += px[i] * py[i];
        }
        timer.stop_comp();
        MPI_Reduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        timer.stop_comm();
        double t_total = timer.total();

        RunRecord r;
        r.prog = "dot_hybrid";
        r.variant = "funneled";
        r.n = n;
        r.procs = p;
        r.threads = threads;
        r.run = run;
        r.init_sec = max_over_procs(t_scatter, MPI_COMM_WORLD);
        r.comp_sec = max_over_procs(timer.comp, MPI_COMM_WORLD);
        r.comm_sec = max_over_procs(timer.comm, MPI_COMM_WORLD);
        r.total_sec = max_over_procs(t_total, MPI_COMM_WORLD);
        if (rank == 0 && run >= 1) {
            r.checksum = result;
            print_run_summary(r);
            printf("thoi gian Scatter = %.6f s\n", r.init_sec);
            append_output_csv(r, csv);
        }
    }

    int status = 0;
    if (check && rank == 0) {
        double ref = 0.0;
        for (long long i = 0; i < n; i++) ref += x[i] * y[i];
        double err = relative_error(result, ref);
        printf("KIEM TRA: %s (Hybrid = %.17g, tuan tu = %.17g, lech = %.3e)\n",
               err < 1e-12 ? "OK" : "SAI", result, ref, err);
        if (err >= 1e-12) status = 2;
    }
    MPI_Finalize();
    return status;
}