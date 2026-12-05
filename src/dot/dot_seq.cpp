#include <cstring>
#include <cstdlib>
#include "common.h"

using namespace common;

// Chay dot product theo cach tuan tu, khong dung OpenMP
int main(int argc, char** argv) {
    long long n = 10000000;
    int runs = 5, warm = 1;
    std::string csv = "output.csv";
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = atoll(argv[++i]);
        else if (strcmp(argv[i], "-runs") == 0 && i + 1 < argc) runs = atoi(argv[++i]);
        else if (strcmp(argv[i], "-warm") == 0 && i + 1 < argc) warm = atoi(argv[++i]);
        else if (strcmp(argv[i], "-csv") == 0 && i + 1 < argc) csv = argv[++i];
    }

    std::vector<double> x, y;
    init_data(x, n, SEED_VEC_X);
    init_data(y, n, SEED_VEC_Y);

    double result = 0.0;
    for (int run = 1 - warm; run <= runs; run++) {
        double t0 = wall_time_sec();
        double sum = 0.0;
        #pragma omp simd reduction(+:sum)
        for (long long i = 0; i < n; i++) {
            sum += x[i] * y[i];
        }
        result = sum;
        double t = wall_time_sec() - t0;

        if (run < 1) continue;
        RunRecord r;
        r.prog = "dot_seq";
        r.variant = "seq";
        r.n = n;
        r.run = run;
        r.comp_sec = t;
        r.total_sec = t;
        r.checksum = result;
        print_run_summary(r);
        printf("   bang thong = %.2f GB/s\n", 16.0 * n / t / 1e9);
        append_output_csv(r, csv);
    }
    return 0;
}