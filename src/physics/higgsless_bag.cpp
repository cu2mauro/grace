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
#include <grace/system/runtime_functions.hh>

#include <vector>

namespace grace {

bag_params_t get_bag_params()
{
    bag_params_t p ;
    p.enabled = get_param<bool>  ("grmhd","higgsless_bag","enabled") ;
#ifndef GRACE_CARTESIAN_COORDINATES
    ASSERT( !p.enabled, "higgsless_bag: requires Cartesian coordinates" ) ;
#endif
    p.v_w     = get_param<double>("grmhd","higgsless_bag","v_w") ;
    p.eps_s   = get_param<double>("grmhd","higgsless_bag","eps_s") ;
    p.eps_b   = get_param<double>("grmhd","higgsless_bag","eps_b") ;
    p.w       = get_param<double>("grmhd","higgsless_bag","wall_width") ;
    p.dim     = get_param<int>   ("grmhd","higgsless_bag","dim") ;
    auto const prof = get_param<std::string>("grmhd","higgsless_bag","wall_profile") ;
    p.profile = prof == "erf" ? 1 : prof == "smoothstep" ? 2 : 0 ;
    p.s_c     = get_param<double>("grmhd","higgsless_bag","wall_cutoff") ;
    p.inv_fc  = p.s_c > 0. ? 1. / bag_step(p.profile, p.s_c) : 1. ;

    auto bx = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_x") ;
    auto by = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_y") ;
    auto bz = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_z") ;
    auto bt = get_param<std::vector<double>>("grmhd","higgsless_bag","bubbles_t") ;
    ASSERT( !p.enabled or ( !bx.empty() and bx.size() <= BAG_MAX_BUBBLES and by.size() == bx.size()
                            and bz.size() == bx.size() and bt.size() == bx.size() ),
            "higgsless_bag: bubbles_x/y/z/t must have equal length in [1," << BAG_MAX_BUBBLES << "]" ) ;
    ASSERT( !p.enabled or p.w > 0. or ( p.dim == 1 and bx.size() == 1 ),
            "higgsless_bag: wall_width = 0 (sharp wall) requires dim = 1 and a single bubble" ) ;
    p.nb = static_cast<int>(bx.size()) ;
    for ( int k = 0 ; k < p.nb ; ++k ) { p.bx[k] = bx[k] ; p.by[k] = by[k] ; p.bz[k] = bz[k] ; p.bt[k] = bt[k] ; }

    char const* ax[3] = {"x", "y", "z"} ;
    for ( int d = 0 ; d < 3 ; ++d ) {
        p.L[d]   = get_param<double>("amr", std::string(ax[d]) + "max") - get_param<double>("amr", std::string(ax[d]) + "min") ;
        p.per[d] = get_param<bool>  ("amr", "periodic_" + std::string(ax[d])) ;
    }
    return p ;
}

// Minkowski background assumed (alpha=1, beta=0, sqrt(gamma)=1).
// Both sources are averaged over the full step [t, t+dt] and thus constant
// across RK stages: any consistent RK scheme then adds exactly dt * (average),
// i.e. tau gains eps_cell(t) - eps_cell(t+dt) per step (exact energy budget),
// and S_i the difference of face values, like an extra -eps in the i-flux of S_i.
// d_i eps = 0 for i >= dim, so only S_i with i < dim get a source.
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
        double c_lo[3] = {0.,0.,0.}, c_hi[3] = {1.,1.,1.} ;
        double lo[3], hi[3] ;
        dcoords.get_physical_coordinates(i,j,k,q,c_lo,lo,1) ;
        dcoords.get_physical_coordinates(i,j,k,q,c_hi,hi,1) ;

        if ( bag.w <= 0. ) {   // sharp wall: dim = 1, one bubble
            double const dtau = ( bag.eps_s - (bag.eps_s - bag.eps_b) * bag_sharp_fraction(bag, lo[0], hi[0], t) )
                              - ( bag.eps_s - (bag.eps_s - bag.eps_b) * bag_sharp_fraction(bag, lo[0], hi[0], t+dt) ) ;
            double const dSx  = ( ( bag.eps_s - (bag.eps_s - bag.eps_b) * bag_sharp_time_fraction(bag, hi[0], t, t+dt) )
                                - ( bag.eps_s - (bag.eps_s - bag.eps_b) * bag_sharp_time_fraction(bag, lo[0], t, t+dt) ) ) * idx(0,q) ;
            new_state(VEC(i,j,k),TAU_,q) += dtfact * dtau ;
            new_state(VEC(i,j,k),SX_,q)  += dt * dtfact * dSx ;
            return ;
        }

        // With the cutoff, eps is constant in the cell over the step (zero source) unless a wall is
        // within s_c w; only those bubbles are evaluated.
        int ks[BAG_MAX_BUBBLES] ; int nk = 0 ;
        for ( int b = 0 ; b < bag.nb ; ++b ) {
            int const cls = bag_classify(bag, b, lo, hi, t, t+dt) ;
            if ( cls == 1 ) return ;
            if ( cls == 2 ) ks[nk++] = b ;
        }
        if ( nk == 0 ) return ;

        new_state(VEC(i,j,k),TAU_,q) += dtfact * ( bag_eps_cell(bag, lo, hi, t, ks, nk) - bag_eps_cell(bag, lo, hi, t+dt, ks, nk) ) ;
        int const sidx[3] = {SX_, SY_, SZ_} ;
        for ( int d = 0 ; d < bag.dim ; ++d ) {
            new_state(VEC(i,j,k),sidx[d],q) += dt * dtfact * idx(d,q)
                * ( bag_eps_face(bag, d, hi[d], lo, hi, t, t+dt, ks, nk) - bag_eps_face(bag, d, lo[d], lo, hi, t, t+dt, ks, nk) ) ;
        }
    }) ;
}

// phi is the cell average used by the source (eps_cell = eps_s - (eps_s - eps_b) phi), evaluated at the
// current time on all cells incl. ghosts; recomputed only when written, so it is not kept up to date otherwise.
void update_bag_phi( int64_t const iter )
{
    using namespace Kokkos ;
    auto const bag = get_bag_params() ;
    if ( !bag.enabled ) return ;
    if ( iter >= 0 ) {
        bool due = false ;
        for ( std::string const key : { "volume_output_every", "plane_surface_output_every", "sphere_surface_output_every"
                                      , "scalar_output_every", "info_output_every" } ) {
            auto const every = get_param<int64_t>("IO", key) ;
            due = due or ( every > 0 and iter % every == 0 ) ;
        }
        if ( !due ) return ;
    }
    double const t = get_simulation_time() ;

    DECLARE_GRID_EXTENTS ;
    auto dcoords = grace::coordinate_system::get().get_device_coord_system() ;
    auto& aux    = grace::variable_list::get().getaux() ;

    auto policy = MDRangePolicy<Rank<GRACE_NSPACEDIM+1>> (
          {VEC(0,0,0),0}
        , {VEC(nx+2*ngz,ny+2*ngz,nz+2*ngz),nq} ) ;

    parallel_for( GRACE_EXECUTION_TAG("IO","higgsless_bag_phi")
                , policy
                , KOKKOS_LAMBDA (VEC(int const& i, int const& j, int const& k), int const& q) {
        double c_lo[3] = {0.,0.,0.}, c_hi[3] = {1.,1.,1.} ;
        double lo[3], hi[3] ;
        dcoords.get_physical_coordinates(i,j,k,q,c_lo,lo,1) ;
        dcoords.get_physical_coordinates(i,j,k,q,c_hi,hi,1) ;

        if ( bag.w <= 0. ) { aux(VEC(i,j,k),PHI_,q) = bag_sharp_fraction(bag, lo[0], hi[0], t) ; return ; }

        int ks[BAG_MAX_BUBBLES] ; int nk = 0 ;
        for ( int b = 0 ; b < bag.nb ; ++b ) {
            int const cls = bag_classify(bag, b, lo, hi, t, t) ;
            if ( cls == 1 ) { aux(VEC(i,j,k),PHI_,q) = 1. ; return ; }
            if ( cls == 2 ) ks[nk++] = b ;
        }
        int const axis[3] = {0, 1, 2} ;
        aux(VEC(i,j,k),PHI_,q) = nk == 0 ? 0. : bag_phi_avg(bag, axis, lo, hi, lo, t, ks, nk) ;
    }) ;
}

}
