#include <omp.h>
#include <cstring>
#include <cstdlib>
#include "common.h"

using namespace common;

// Chay dot product theo cach OpenMP, dung reduction
int main(int argc, char** argv) {
    long long n = 10000000;
    int runs = 5, warm = 1, threads = 4;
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

    std::vector<double> x, y;
    init_data(x, n, SEED_VEC_X);
    init_data(y, n, SEED_VEC_Y);
    const double* px = x.data();
    const double* py = y.data();

    double result = 0.0;
    for (int run = 1 - warm; run <= runs; run++) {
        double t0 = wall_time_sec();
        double sum = 0.0;
        #pragma omp parallel for simd reduction(+:sum) schedule(static)
        for (long long i = 0; i < n; i++) {
            sum += px[i] * py[i];
        }
        result = sum;
        double t = wall_time_sec() - t0;

        if (run < 1) continue;
        RunRecord r;
        r.prog = "dot_omp";
        r.variant = "reduction";
        r.n = n;
        r.threads = threads;
        r.run = run;
        r.comp_sec = t;
        r.total_sec = t;
        r.checksum = result;
        print_run_summary(r);
        printf("   bang thong = %.2f GB/s\n", 16.0 * n / t / 1e9);
        append_output_csv(r, csv);
    }

    if (check) {
        double ref = 0.0;
        for (long long i = 0; i < n; i++) ref += x[i] * y[i];
        double err = relative_error(result, ref);
        printf("KIEM TRA: %s (OpenMP = %.17g, tuan tu = %.17g, lech = %.3e)\n",
               err < 1e-12 ? "OK" : "SAI", result, ref, err);
        if (err >= 1e-12) return 2;
    }
    return 0;
}
