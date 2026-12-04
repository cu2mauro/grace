/**
 * @file higgsless_bag.hh
 * @brief Higgsless bag model: prescribed vacuum energy eps(x,t) acting on the
 *        fluid through d_mu T^{mu nu}_fluid = d^nu eps (flat space only).
 *
 * Phase logic (bag_broken_*) is kept separate from the source kernel so that
 * the prescribed schedule can later be replaced by a local update rule.
 */
#ifndef GRACE_PHYSICS_HIGGSLESS_BAG_HH
#define GRACE_PHYSICS_HIGGSLESS_BAG_HH

#include <grace_config.h>
#include <grace/data_structures/grace_data_structures.hh>

#include <Kokkos_Core.hpp>

namespace grace {

#define BAG_MAX_BUBBLES 64

struct bag_params_t {
    bool   enabled ;
    double x_n, t_n ;   //!< nucleation point and time (planar bubble)
    double v_w ;        //!< wall speed
    double eps_s ;      //!< vacuum energy, symmetric phase
    double eps_b ;      //!< vacuum energy, broken phase
    double w ;          //!< wall width (tanh profile); 0 = sharp wall
    // general path (bubble list and/or dim = 2): quadrature averages, w > 0 required
    bool   general ;
    int    dim ;                                        //!< 1: planar in x, 2: circular in (x,y)
    int    nb ;                                         //!< number of bubbles
    double bx[BAG_MAX_BUBBLES], by[BAG_MAX_BUBBLES], bt[BAG_MAX_BUBBLES] ;
    double L[2] ; bool per[2] ;                         //!< box lengths, periodicity (minimum image)
} ;

bag_params_t get_bag_params() ;

/* ---------------------------- phase logic -------------------------------- */
//! log(cosh(z)), overflow-free
KOKKOS_INLINE_FUNCTION double bag_logcosh(double z)
{
    double const a = fabs(z) ;
    return a + log1p(exp(-2.*a)) - log(2.) ;
}

//! Broken-phase fraction of the segment [a,b] at time t:
//! sharp (w = 0): broken where |x - x_n| < R = v_w (t - t_n);
//! smooth (w > 0): phi = [tanh((x-x_n+R)/w) - tanh((x-x_n-R)/w)]/2, averaged exactly.
KOKKOS_INLINE_FUNCTION double
bag_broken_fraction(bag_params_t const& p, double a, double b, double t)
{
    double const R = p.v_w * (t - p.t_n) ;
    if ( R <= 0. ) return 0. ;
    if ( p.w > 0. ) {
        double const lo = p.x_n - R, hi = p.x_n + R ;
        return 0.5 * p.w / (b - a) * ( bag_logcosh((b-lo)/p.w) - bag_logcosh((a-lo)/p.w)
                                     - bag_logcosh((b-hi)/p.w) + bag_logcosh((a-hi)/p.w) ) ;
    }
    return fmax(0., fmin(b, p.x_n + R) - fmax(a, p.x_n - R)) / (b - a) ;
}

//! Fraction of the time interval [t0,t1] during which the point x is broken.
KOKKOS_INLINE_FUNCTION double
bag_broken_time_fraction(bag_params_t const& p, double x, double t0, double t1)
{
    if ( p.w > 0. ) {
        double const s  = x - p.x_n ;
        double const R0 = p.v_w * fmax(0., t0 - p.t_n) ;
        double const R1 = p.v_w * fmax(0., t1 - p.t_n) ;
        return 0.5 * p.w / (p.v_w * (t1 - t0))
             * ( bag_logcosh((s+R1)/p.w) - bag_logcosh((s+R0)/p.w)
               + bag_logcosh((s-R1)/p.w) - bag_logcosh((s-R0)/p.w) ) ;
    }
    double const t_arr = p.t_n + fabs(x - p.x_n) / p.v_w ;
    return fmin(1., fmax(0., (t1 - fmax(t0, t_arr)) / (t1 - t0))) ;
}

/* ------------------- general path: several bubbles, dim 1 or 2 ------------ */
//! Broken fraction at a point: union of tanh bubbles, phi = 1 - prod_k (1 - phi_k).
KOKKOS_INLINE_FUNCTION double
bag_phi_point(bag_params_t const& p, double x, double y, double t)
{
    double q = 1. ;
    for ( int k = 0 ; k < p.nb ; ++k ) {
        double const R = p.v_w * fmax(0., t - p.bt[k]) ;
        if ( R <= 0. ) continue ;
        double dx = x - p.bx[k] ;
        if ( p.per[0] ) dx -= p.L[0] * round(dx / p.L[0]) ;
        double r = fabs(dx) ;
        if ( p.dim == 2 ) {
            double dy = y - p.by[k] ;
            if ( p.per[1] ) dy -= p.L[1] * round(dy / p.L[1]) ;
            r = sqrt(dx*dx + dy*dy) ;
        }
        q *= 1. - 0.5 * ( tanh((r + R) / p.w) - tanh((r - R) / p.w) ) ;
    }
    return 1. - q ;
}

//! 4-point Gauss-Legendre on [-1,1]
KOKKOS_INLINE_FUNCTION void bag_gauss4(double* xg, double* wg)
{
    xg[0] = -0.8611363115940526 ; xg[1] = -0.3399810435848563 ; xg[2] = -xg[1] ; xg[3] = -xg[0] ;
    wg[0] =  0.3478548451374538 ; wg[1] =  0.6521451548625461 ; wg[2] =  wg[1] ; wg[3] =  wg[0] ;
}

//! Average of eps over the cell [x0,x1] x [y0,y1] at time t (y ignored if dim = 1).
KOKKOS_INLINE_FUNCTION double
bag_eps_cell_gen(bag_params_t const& p, double x0, double x1, double y0, double y1, double t)
{
    double xg[4], wg[4] ; bag_gauss4(xg, wg) ;
    int const ny = p.dim == 2 ? 4 : 1 ;
    double phi = 0. ;
    for ( int a = 0 ; a < 4 ; ++a ) for ( int b = 0 ; b < ny ; ++b ) {
        double const x = 0.5*(x0+x1) + 0.5*(x1-x0)*xg[a] ;
        double const y = p.dim == 2 ? 0.5*(y0+y1) + 0.5*(y1-y0)*xg[b] : y0 ;
        phi += 0.5 * wg[a] * ( p.dim == 2 ? 0.5 * wg[b] : 1. ) * bag_phi_point(p, x, y, t) ;
    }
    return p.eps_s - (p.eps_s - p.eps_b) * phi ;
}

//! Average of eps over a face and over [t0,t1]: face normal to d (0: x, 1: y) at coordinate c,
//! spanning [s0,s1] in the other direction (ignored if dim = 1).
KOKKOS_INLINE_FUNCTION double
bag_eps_face_gen(bag_params_t const& p, int d, double c, double s0, double s1, double t0, double t1)
{
    double xg[4], wg[4] ; bag_gauss4(xg, wg) ;
    int const ns = p.dim == 2 ? 4 : 1 ;
    double phi = 0. ;
    for ( int a = 0 ; a < 4 ; ++a ) for ( int b = 0 ; b < ns ; ++b ) {
        double const t = 0.5*(t0+t1) + 0.5*(t1-t0)*xg[a] ;
        double const s = p.dim == 2 ? 0.5*(s0+s1) + 0.5*(s1-s0)*xg[b] : s0 ;
        double const wgt = 0.5 * wg[a] * ( p.dim == 2 ? 0.5 * wg[b] : 1. ) ;
        phi += wgt * ( d == 0 ? bag_phi_point(p, c, s, t) : bag_phi_point(p, s, c, t) ) ;
    }
    return p.eps_s - (p.eps_s - p.eps_b) * phi ;
}
/* ------------------------------------------------------------------------- */

//! Cell average of eps over [a,b] at time t.
KOKKOS_INLINE_FUNCTION double
bag_eps_cell(bag_params_t const& p, double a, double b, double t)
{
    return p.eps_s - (p.eps_s - p.eps_b) * bag_broken_fraction(p, a, b, t) ;
}

//! Time average of eps at the point x over [t0,t1].
KOKKOS_INLINE_FUNCTION double
bag_eps_face(bag_params_t const& p, double x, double t0, double t1)
{
    return p.eps_s - (p.eps_s - p.eps_b) * bag_broken_time_fraction(p, x, t0, t1) ;
}

//! Adds the step-averaged sources -d_t eps (to tau) and +d_i eps (to S_x, and S_y if dim = 2)
/* ------------------------------- AMR ------------------------------------- */
//! Distance of (x,y) from the center of bubble k (minimum image; dim 1: |x - x_k|).
KOKKOS_INLINE_FUNCTION double
bag_center_dist(bag_params_t const& p, int k, double x, double y)
{
    double dx = x - p.bx[k] ;
    if ( p.per[0] ) dx -= p.L[0] * round(dx / p.L[0]) ;
    if ( p.dim == 1 ) return fabs(dx) ;
    double dy = y - p.by[k] ;
    if ( p.per[1] ) dy -= p.L[1] * round(dy / p.L[1]) ;
    return sqrt(dx*dx + dy*dy) ;
}

//! True if (x,y) lies within buf of a wall present at time t: |r_k - v_w (t - t_k)| < buf.
//! Also true before nucleation, at the site, once t_k - t < buf / v_w (pre-refinement).
//! Wall points deeper than buf inside another bubble are ignored (merged walls).
KOKKOS_INLINE_FUNCTION bool
bag_near_wall(bag_params_t const& p, double x, double y, double t, double buf)
{
    for ( int k = 0 ; k < p.nb ; ++k ) {
        if ( fabs(bag_center_dist(p, k, x, y) - p.v_w * (t - p.bt[k])) >= buf ) continue ;
        bool swallowed = false ;
        for ( int j = 0 ; j < p.nb and !swallowed ; ++j )
            swallowed = j != k and bag_center_dist(p, j, x, y) < p.v_w * (t - p.bt[j]) - buf ;
        if ( !swallowed ) return true ;
    }
    return false ;
}

//! over [t, t+dt], weighted by the RK stage factor dtfact.
void add_bag_source_terms( double const t, double const dt, double const dtfact
                         , var_array_t& new_state ) ;

}

#endif /* GRACE_PHYSICS_HIGGSLESS_BAG_HH */
