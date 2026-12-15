/**
 * @file gw_uij.cpp
 * @brief Linearized GW field u_ij (see gw_uij.hh).
 */
#include <grace_config.h>

#include <grace/physics/gw_uij.hh>
#include <grace/config/config_parser.hh>
#include <grace/amr/amr_functions.hh>
#include <grace/utils/grace_utils.hh>
#include <grace/errors/assert.hh>

namespace grace {

bool gw_uij_enabled()
{
    bool const on = get_param<bool>("grmhd","gw_uij","enabled") ;
#ifndef GRACE_ENABLE_GW_UIJ
    ASSERT( !on, "gw_uij: rebuild with -DGRACE_ENABLE_GW_UIJ=ON" ) ;
#endif
#if !defined(GRACE_CARTESIAN_COORDINATES) || GRACE_METRIC_EVOL != GRACE_METRIC_EVOL_COWLING
    ASSERT( !on, "gw_uij: requires Cartesian coordinates and Cowling (flat background)" ) ;
#endif
    return on ;
}

// RK stage: new += dt dtfact L(old), with aux (rho, eps, press, zvec) consistent with old.
// 4th-order centred Laplacian (needs ngz >= 2). t is the step's start time, so t_start switches whole steps.
void add_gw_source_terms( double const t, double const dt, double const dtfact
                        , var_array_t& new_state, var_array_t& old_state )
{
#ifdef GRACE_ENABLE_GW_UIJ
    using namespace Kokkos ;
    if ( !gw_uij_enabled() ) return ;
    if ( t < get_param<double>("grmhd","gw_uij","t_start") ) return ;

    DECLARE_GRID_EXTENTS ;
    auto& idx = grace::variable_list::get().getinvspacings() ;
    auto& aux = grace::variable_list::get().getaux() ;

    auto policy = MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
          {VEC(ngz,ngz,ngz),0}
        , {VEC(nx+ngz,ny+ngz,nz+ngz),nq} ) ;

    parallel_for( GRACE_EXECUTION_TAG("EVOL","gw_uij_rhs")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        double const e_p = aux(VEC(i,j,k),RHO_,q) * ( 1. + aux(VEC(i,j,k),EPS_,q) ) + aux(VEC(i,j,k),PRESS_,q) ;
        double const z[3] = { aux(VEC(i,j,k),ZVECX_,q), aux(VEC(i,j,k),ZVECY_,q), aux(VEC(i,j,k),ZVECZ_,q) } ;
        double const ix2[3] = { idx(0,q)*idx(0,q), idx(1,q)*idx(1,q), idx(2,q)*idx(2,q) } ;
        int c = 0 ;
        for ( int a = 0 ; a < 3 ; ++a ) {
            for ( int b = a ; b < 3 ; ++b, ++c ) {
                int const iu = GWUXX_ + c, ip = GWPXX_ + c ;
                auto const u = [&] (int di, int dj, int dk) { return old_state(VEC(i+di,j+dj,k+dk),iu,q) ; } ;
                double const u0 = 30. * u(0,0,0) ;
                double const lap =
                    ( -u(2,0,0) + 16.*u(1,0,0) - u0 + 16.*u(-1,0,0) - u(-2,0,0) ) * ix2[0] / 12.
                  + ( -u(0,2,0) + 16.*u(0,1,0) - u0 + 16.*u(0,-1,0) - u(0,-2,0) ) * ix2[1] / 12.
                  + ( -u(0,0,2) + 16.*u(0,0,1) - u0 + 16.*u(0,0,-1) - u(0,0,-2) ) * ix2[2] / 12. ;
                new_state(VEC(i,j,k),iu,q) += dt * dtfact * old_state(VEC(i,j,k),ip,q) ;
                new_state(VEC(i,j,k),ip,q) += dt * dtfact * ( lap + e_p * z[a] * z[b] ) ;
            }
        }
    }) ;
#endif
}

}
