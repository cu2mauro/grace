/**
 * @file gw_uij.hh
 * Compiled in only with -DGRACE_ENABLE_GW_UIJ=ON (otherwise stubs; enabled: true is an error).
 * @brief Linearized GWs on flat space (Hindmarsh et al. 2014): d_t u_ij = p_ij, d_t p_ij = lap u_ij + S_ij,
 *        S_ij = (e+p) z_i z_j (fluid stress without the trace-only p delta_ij; G is put back in post-processing,
 *        h_ij^TT = 16 pi G Lambda u_ij). Source on for t >= t_start (u = p = 0 before), Cowling, Cartesian, Minkowski.
 */
#ifndef GRACE_PHYSICS_GW_UIJ_HH
#define GRACE_PHYSICS_GW_UIJ_HH

#include <grace_config.h>
#include <grace/data_structures/grace_data_structures.hh>

namespace grace {

bool gw_uij_enabled() ;

void add_gw_source_terms( double const t, double const dt, double const dtfact
                        , var_array_t& new_state, var_array_t& old_state ) ;

}

#endif
