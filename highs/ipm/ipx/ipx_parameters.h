#ifndef IPX_PARAMETERS_H_
#define IPX_PARAMETERS_H_

#include "io/HighsIO.h"
#include "ipm/ipx/ipx_config.h"
#include <iostream>

#ifdef __cplusplus
extern "C" {
#endif
struct ipx_parameters {
    /* Solver control */
    ipxint display;
    const char* logfile;
    double print_interval;
    double time_limit;
    bool analyse_basis_data;

    /* Preprocessing */
    ipxint dualize;
    ipxint scale;

    /* Interior point method */
    ipxint ipm_maxiter;
    double ipm_feasibility_tol;
    double ipm_optimality_tol;
    double ipm_drop_primal;
    double ipm_drop_dual;

    /* Linear solver */
    double kkt_tol;

    /* Basis construction in IPM */
    ipxint crash_basis;
    double dependency_tol;
    double volume_tol;
    ipxint rows_per_slice;
    ipxint maxskip_updates;

    /* LU factorization */
    ipxint lu_kernel;
    double lu_pivottol;
    ipxint lu_backend; /* 0: default BasicLu, 1: gtopt-lu (gtlu) crossover */

    /* Crossover */
    ipxint run_crossover;
    double start_crossover_tol;
    double pfeasibility_tol;
    double dfeasibility_tol;

    /* Debugging */
    ipxint debug;
    ipxint switchiter;
    ipxint stop_at_switch;
    ipxint update_heuristic;
    ipxint maxpasses;

    /* Centring */
    ipxint run_centring;
    ipxint max_centring_steps;
    double centring_ratio_tolerance;
    double centring_ratio_reduction;
    double centring_alpha_scaling;
    ipxint bad_products_tolerance;

    /* HiGHS logging parameters */
    bool highs_logging;
    bool timeless_log;
    const HighsLogOptions* log_options;

    /* Crossover after an IPM that stopped with no progress (gtopt fork):
       when nonzero and crossover is not off, crossover runs from the final
       iterate if its relative primal and dual residuals are at most
       no_progress_crossover_tol. Appended last to keep the layout of the
       fields before it. */
    ipxint crossover_after_no_progress;
    double no_progress_crossover_tol;
    /* IPM iterations allowed once the iterate is feasible and optimal but
       its residuals after dropping to complementarity are above
       start_crossover_tol (gtopt fork): beyond them the IPM stops optimal
       and crossover starts from the current iterate. Negative: no limit. */
    ipxint crossover_start_max_optimal_iter;
    /* The limit above applies only when the relative residuals after
       dropping are at most this factor times start_crossover_tol. */
    double crossover_start_max_residual_factor;
    /* When nonzero, the caller has checked the loaded starting point: the
       main IPM makes no iteration from it, and crossover starts from it even
       if the check of the IPM would refuse it (gtopt fork). */
    ipxint accept_starting_point;
};

#ifdef __cplusplus
}
#endif

#endif  /* IPX_PARAMETERS_H_ */
