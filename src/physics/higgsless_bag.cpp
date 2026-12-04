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
#include <grace/errors/assert.hh>

#include <vector>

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

    p.dim = get_param<int>("grmhd","higgsless_bag","dim") ;
    auto bx = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_x") ;
    auto by = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_y") ;
    auto bt = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_t") ;
    p.general = p.dim > 1 or !bx.empty() ;
    if ( bx.empty() ) { bx = {p.x_n} ; bt = {p.t_n} ; }     // single bubble from x_n, t_n
    if ( by.empty() ) by.assign(bx.size(), 0.) ;
    ASSERT( bt.size() == bx.size() and by.size() == bx.size() and bx.size() <= BAG_MAX_BUBBLES,
            "higgsless_bag: bubbles_x/y/t must have equal length <= " << BAG_MAX_BUBBLES ) ;
    ASSERT( !p.general or p.w > 0., "higgsless_bag: bubble list or dim = 2 requires wall_width > 0" ) ;
    p.nb = static_cast<int>(bx.size()) ;
    for ( int k = 0 ; k < p.nb ; ++k ) { p.bx[k] = bx[k] ; p.by[k] = by[k] ; p.bt[k] = bt[k] ; }
    p.L[0]   = get_param<double>("amr","xmax") - get_param<double>("amr","xmin") ;
    p.L[1]   = get_param<double>("amr","ymax") - get_param<double>("amr","ymin") ;
    p.per[0] = get_param<bool>("amr","periodic_x") ;
    p.per[1] = get_param<bool>("amr","periodic_y") ;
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

        if ( bag.general ) {
            double c_ylo[3] = {0.5,0.,0.5}, c_yhi[3] = {0.5,1.,0.5} ;
            double y_lo[3], y_hi[3] ;
            dcoords.get_physical_coordinates(i,j,k,q,c_ylo,y_lo,1) ;
            dcoords.get_physical_coordinates(i,j,k,q,c_yhi,y_hi,1) ;
            double const x0 = x_lo[0], x1 = x_hi[0], y0 = y_lo[1], y1 = y_hi[1] ;
            new_state(VEC(i,j,k),TAU_,q) += dtfact * ( bag_eps_cell_gen(bag, x0, x1, y0, y1, t)
                                                     - bag_eps_cell_gen(bag, x0, x1, y0, y1, t+dt) ) ;
            new_state(VEC(i,j,k),SX_,q)  += dt * dtfact * idx(0,q)
                * ( bag_eps_face_gen(bag, 0, x1, y0, y1, t, t+dt) - bag_eps_face_gen(bag, 0, x0, y0, y1, t, t+dt) ) ;
            if ( bag.dim == 2 )
            new_state(VEC(i,j,k),SY_,q)  += dt * dtfact * idx(1,q)
                * ( bag_eps_face_gen(bag, 1, y1, x0, x1, t, t+dt) - bag_eps_face_gen(bag, 1, y0, x0, x1, t, t+dt) ) ;
            return ;
        }

        double const dtau = bag_eps_cell(bag, x_lo[0], x_hi[0], t)
                          - bag_eps_cell(bag, x_lo[0], x_hi[0], t+dt) ;
        double const dSx  = ( bag_eps_face(bag, x_hi[0], t, t+dt)
                            - bag_eps_face(bag, x_lo[0], t, t+dt) ) * idx(0,q) ;

        new_state(VEC(i,j,k),TAU_,q) += dtfact * dtau ;
        new_state(VEC(i,j,k),SX_,q)  += dt * dtfact * dSx ;
    }) ;
}

}
