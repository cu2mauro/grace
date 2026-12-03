/**
 * @file higgsless_bag.cpp
 * @brief Source terms of the Higgsless bag model (see higgsless_bag.hh).
 */
#include <grace_config.h>

#include <grace/physics/higgsless_bag.hh>
#include <grace/config/config_parser.hh>
#include <grace/amr/amr_functions.hh>
#include <grace/coordinates/coordinate_systems.hh>
#include <grace/utils/grace_utils.hh>

namespace grace {

bag_params_t get_bag_params()
{
    bag_params_t p ;
    p.enabled = get_param<bool>  ("grmhd","higgsless_bag","enabled") ;
    p.x_n     = get_param<double>("grmhd","higgsless_bag","x_n") ;
    p.t_n     = get_param<double>("grmhd","higgsless_bag","t_n") ;
    p.v_w     = get_param<double>("grmhd","higgsless_bag","v_w") ;
    p.eps_s   = get_param<double>("grmhd","higgsless_bag","eps_s") ;
    p.eps_b   = get_param<double>("grmhd","higgsless_bag","eps_b") ;
    p.w       = get_param<double>("grmhd","higgsless_bag","wall_width") ;
    return p ;
}

// Minkowski background assumed (alpha=1, beta=0, sqrt(gamma)=1).
// Both sources are averaged over the full step [t, t+dt] and thus constant
// across RK stages: any consistent RK scheme then adds exactly dt * (average),
// i.e. tau gains eps_cell(t) - eps_cell(t+dt) per step (exact energy budget),
// and S_x the difference of face values, like an extra -eps in the x-flux of S_x.
void add_bag_source_terms( double const t, double const dt, double const dtfact
                         , var_array_t& new_state )
{
    using namespace Kokkos ;
    auto const bag = get_bag_params() ;
    if ( !bag.enabled ) return ;

    DECLARE_GRID_EXTENTS ;
    auto dcoords = grace::coordinate_system::get().get_device_coord_system() ;
    auto& idx    = grace::variable_list::get().getinvspacings() ;

    auto policy = MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
          {VEC(ngz,ngz,ngz),0}
        , {VEC(nx+ngz,ny+ngz,nz+ngz),nq} ) ;

    parallel_for( GRACE_EXECUTION_TAG("EVOL","higgsless_bag_sources")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        double c_lo[3] = {0.,0.5,0.5}, c_hi[3] = {1.,0.5,0.5} ;
        double x_lo[3], x_hi[3] ;
        dcoords.get_physical_coordinates(i,j,k,q,c_lo,x_lo,1) ;
        dcoords.get_physical_coordinates(i,j,k,q,c_hi,x_hi,1) ;

        double const dtau = bag_eps_cell(bag, x_lo[0], x_hi[0], t)
                          - bag_eps_cell(bag, x_lo[0], x_hi[0], t+dt) ;
        double const dSx  = ( bag_eps_face(bag, x_hi[0], t, t+dt)
                            - bag_eps_face(bag, x_lo[0], t, t+dt) ) * idx(0,q) ;

        new_state(VEC(i,j,k),TAU_,q) += dtfact * dtau ;
        new_state(VEC(i,j,k),SX_,q)  += dt * dtfact * dSx ;
    }) ;
}

}
