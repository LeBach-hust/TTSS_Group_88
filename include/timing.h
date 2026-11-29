#ifndef TIMING_H
#define TIMING_H
#include <mpi.h>
struct PhaseTimer {
    double comp = 0.0;    // tong thoi gian tinh
    double comm = 0.0;    // tong thoi gian truyen
    double t_start = 0.0; 
    double t_last = 0.0;  

    void start() {
        comp = 0.0;
        comm = 0.0;
        t_start = MPI_Wtime();
        t_last = t_start;
    }
    void stop_comp() {
        double now = MPI_Wtime();
        comp += now - t_last;
        t_last = now;
    }
    void stop_comm() {
        double now = MPI_Wtime();
        comm += now - t_last;
        t_last = now;
    }
    double total() const {
        return MPI_Wtime() - t_start;
    }
};

inline double max_over_procs(double x, MPI_Comm comm) {
    double result = 0.0;
    MPI_Allreduce(&x, &result, 1, MPI_DOUBLE, MPI_MAX, comm);
    return result;
}

#endif