#include <mpi.h>
#include <cstring>
#include <cstdlib>
#include "common.h"
#include "timing.h"

using namespace common;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    long long n = 10000000;
    int runs = 5, warm = 1;
    bool check = false;
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoll(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
        else if (strcmp(argv[i], "-check") == 0) check = true;
    }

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
        timer.start_comp();
        double local = 0.0;
        for (int i = 0; i < m; i++) {
            local += xl[i] * yl[i];
        }
        timer.stop_comp();
        timer.start_comm();
        MPI_Reduce(&local, &result, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        timer.stop_comm();
        timer.stop();

        RunRecord r;
        r.prog = "dot_mpi";
        r.variant = "scatterv_reduce";
        r.n = n;
        r.procs = p;
        r.run = run;
        timer.init_sec = t_scatter;
        PhaseTimer tmax = reduce_max(timer, MPI_COMM_WORLD);  // max qua cac tien trinh
        r.init_sec = tmax.init_sec;
        r.comp_sec = tmax.comp_sec;
        r.comm_sec = tmax.comm_sec;
        r.total_sec = tmax.total_sec;
        if (rank == 0 && run >= 1) {
            r.checksum = result;
            print_run_summary(r);
            printf("   thoi gian Scatter = %.6f s\n", r.init_sec);
            append_output_csv(r, csv);
        }
    }

    int status = 0;
    if (check && rank == 0) {
        double ref = 0.0;
        for (long long i = 0; i < n; i++) ref += x[i] * y[i];
        double err = relative_error(result, ref);
        printf("KIEM TRA: %s (MPI = %.17g, tuan tu = %.17g, lech = %.3e)\n",
               err < 1e-12 ? "OK" : "SAI", result, ref, err);
        if (err >= 1e-12) status = 2;
    }
    MPI_Finalize();
    return status;
}