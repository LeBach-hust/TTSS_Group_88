#include <mpi.h>
#include <omp.h>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "../../include/common.h"
#include "../../include/timing.h"

namespace {

double dot_sequential(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0.0;
    size_t n = x.size();
    for (size_t i = 0; i < n; ++i) sum += x[i] * y[i];
    return sum;
}

double dot_local_omp(const double* local_x, const double* local_y, int local_n) {
    double sum = 0.0;
    #pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int i = 0; i < local_n; ++i) {
        sum += local_x[i] * local_y[i];
    }
    return sum;
}

} 

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, p = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) {
            std::cerr << "[ERROR] MPI khong ho tro MPI_THREAD_FUNNELED (provided="
                      << provided << ")\n";
        }
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    size_t N = 1000003;
    int run_id = 1;
    std::string csv_path;
    bool verify = true;

    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-n" || arg == "--n") && i + 1 < argc) {
            N = static_cast<size_t>(std::stoull(argv[++i]));
        } else if ((arg == "-r" || arg == "--run") && i + 1 < argc) {
            run_id = std::stoi(argv[++i]);
        } else if ((arg == "-o" || arg == "--csv") && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--no-verify") {
            verify = false;
        } else if (!arg.empty() && arg[0] != '-') {
            ++pos_arg;
            if (pos_arg == 1) N = static_cast<size_t>(std::stoull(arg));
            else if (pos_arg == 2) run_id = std::stoi(arg);
            else if (pos_arg == 3) csv_path = arg;
        }
    }

    const int threads = omp_get_max_threads();

    std::vector<int> sendcounts(p, 0);
    std::vector<int> displs(p, 0);
    size_t base_count = N / static_cast<size_t>(p);
    size_t remainder  = N % static_cast<size_t>(p);

    int offset = 0;
    for (int i = 0; i < p; ++i) {
        sendcounts[i] = static_cast<int>(base_count + (static_cast<size_t>(i) < remainder ? 1 : 0));
        displs[i]     = offset;
        offset       += sendcounts[i];
    }

    int local_n = sendcounts[rank];
    std::vector<double> local_x(local_n, 0.0);
    std::vector<double> local_y(local_n, 0.0);

    std::vector<double> global_x;
    std::vector<double> global_y;
    double t_gen_start = MPI_Wtime();
    if (rank == 0) {
        common::init_data(global_x, N, common::SEED_VEC_X);
        common::init_data(global_y, N, common::SEED_VEC_Y);
    }
    double t_gen_data = MPI_Wtime() - t_gen_start;

    MPI_Barrier(MPI_COMM_WORLD);

    PhaseTimer timer;
    timer.start();

    timer.start_init();
    MPI_Scatterv(rank == 0 ? global_x.data() : nullptr, sendcounts.data(), displs.data(),
                 MPI_DOUBLE, local_x.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? global_y.data() : nullptr, sendcounts.data(), displs.data(),
                 MPI_DOUBLE, local_y.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    timer.stop_init();

    timer.start_comp();
    double local_dot = dot_local_omp(local_x.data(), local_y.data(), local_n);
    timer.stop_comp();

    double global_dot = 0.0;
    timer.start_comm();
    MPI_Reduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    timer.stop_comm();

    timer.stop();
    PhaseTimer max_t = reduce_max(timer, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "[dot_hybrid | config] procs=" << p
                  << " threads=" << threads
                  << " n=" << N << "\n";

        common::RunRecord rec;
        rec.prog = "dot_hybrid";
        rec.variant = "scatterv_reduce_omp";
        rec.n = N;
        rec.procs = p;
        rec.threads = threads;
        rec.block = 0;
        rec.chunk = 0;
        rec.run = run_id;
        rec.init_sec = max_t.init_sec;   
        rec.comp_sec = max_t.comp_sec;
        rec.comm_sec = max_t.comm_sec;
        rec.total_sec = max_t.total_sec;
        rec.checksum = global_dot;

        common::print_run_summary(rec);
        std::cout << std::fixed << std::setprecision(6)
                  << "[dot_hybrid | timing] scatter_sec=" << max_t.init_sec << "s"
                  << " gen_data_sec=" << t_gen_data << "s\n";

        bool pass = true;
        if (verify) {
            double ref_dot = dot_sequential(global_x, global_y);
            double rel_err = common::relative_error(global_dot, ref_dot);
            pass = (rel_err < 1e-12);

            std::cout << std::scientific << std::setprecision(12)
                      << "[dot_hybrid | verify] hybrid=" << global_dot
                      << " seq=" << ref_dot
                      << " rel_err=" << rel_err
                      << " status=" << (pass ? "PASS" : "FAIL") << "\n";
        }

        if (pass && !csv_path.empty()) {
            common::append_output_csv(rec, csv_path);
        }

        if (!pass) {
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}