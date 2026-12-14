/**
 * @file higgsless_bag.hh
 * @brief Higgsless bag model: prescribed vacuum energy eps(x,t) acting on the
 *        fluid through d_mu T^{mu nu}_fluid = d^nu eps (flat space only).
 *
 * Phase logic (bag_phi_*, bag_sharp_*) is kept separate from the source kernel so that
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
    double v_w ;        //!< wall speed
    double eps_s ;      //!< vacuum energy, symmetric phase
    double eps_b ;      //!< vacuum energy, broken phase
    double w ;          //!< wall width = 1/(max slope of the profile); 0 = sharp wall (dim = 1, one bubble only)
    int    profile ;    //!< wall profile: 0 tanh, 1 erf, 2 compact quintic smoothstep
    double s_c ;        //!< wall cutoff: f -> f/f(s_c) clipped to +-1 for |s| >= s_c; 0 = off
    double inv_fc ;     //!< 1/f(s_c) (1 if off)
    int    dim ;        //!< the distance uses the first dim coordinates: 1 planar, 2 cylindrical, 3 spherical
    int    nb ;         //!< number of bubbles
    double bx[BAG_MAX_BUBBLES], by[BAG_MAX_BUBBLES], bz[BAG_MAX_BUBBLES] ; //!< centers
    double bt[BAG_MAX_BUBBLES] ;                                           //!< nucleation times
    double L[3] ; bool per[3] ;                         //!< box lengths, periodicity (minimum image)
} ;

bag_params_t get_bag_params() ;

/* ---------------------------- phase logic -------------------------------- */
//! Odd step f(s), f(+-inf) = +-1, f'(0) = 1.
KOKKOS_INLINE_FUNCTION double
bag_step(int profile, double s)
{
    if ( profile == 1 ) return erf(0.88622692545275801 * s) ;          // sqrt(pi)/2
    if ( profile == 2 ) {
        double const x = fmin(1., fmax(-1., s / 1.875)) ;
        return x * (15. - x*x * (10. - 3. * x*x)) / 8. ;
    }
    return tanh(s) ;
}

//! bag_step rescaled to reach +-1 exactly at |s| = s_c (continuous, constant beyond); unchanged if s_c = 0.
KOKKOS_INLINE_FUNCTION double
bag_step_cut(bag_params_t const& p, double s)
{
    if ( p.s_c <= 0. ) return bag_step(p.profile, s) ;
    if ( s >=  p.s_c ) return  1. ;
    if ( s <= -p.s_c ) return -1. ;
    return fmin(1., fmax(-1., bag_step(p.profile, s) * p.inv_fc)) ;
}

//! Broken fraction at the point x[3]: union of tanh bubbles, phi = 1 - prod_k (1 - phi_k),
//! phi_k = [f((r+R)/w) - f((r-R)/w)]/2 (f = bag_step_cut), R = v_w (t - t_k), r = distance in the first dim coordinates.
//! Only the nk bubbles listed in ks are evaluated (the others must have phi_k = 0).
KOKKOS_INLINE_FUNCTION double
bag_phi_point(bag_params_t const& p, double const* x, double t, int const* ks, int nk)
{
    double q = 1. ;
    for ( int ik = 0 ; ik < nk ; ++ik ) {
        int const k = ks[ik] ;
        double const R = p.v_w * fmax(0., t - p.bt[k]) ;
        if ( R <= 0. ) continue ;
        double const c[3] = {p.bx[k], p.by[k], p.bz[k]} ;
        double r2 = 0. ;
        for ( int d = 0 ; d < p.dim ; ++d ) {
            double dd = x[d] - c[d] ;
            if ( p.per[d] ) dd -= p.L[d] * round(dd / p.L[d]) ;
            r2 += dd*dd ;
        }
        double const r = sqrt(r2) ;
        q *= 1. - 0.5 * ( bag_step_cut(p, (r + R) / p.w) - bag_step_cut(p, (r - R) / p.w) ) ;
    }
    return 1. - q ;
}

//! 4-point Gauss-Legendre on [-1,1]
KOKKOS_INLINE_FUNCTION void bag_gauss4(double* xg, double* wg)
{
    xg[0] = -0.8611363115940526 ; xg[1] = -0.3399810435848563 ; xg[2] = -xg[1] ; xg[3] = -xg[0] ;
    wg[0] =  0.3478548451374538 ; wg[1] =  0.6521451548625461 ; wg[2] =  wg[1] ; wg[3] =  wg[0] ;
}

//! Average of phi over a dim-dimensional box (4^dim Gauss points). Slot n < dim spans [lo[n],hi[n]]
//! along axis[n]: a coordinate index, or -1 for time. Coordinates on no axis are taken from x0, at time t0.
KOKKOS_INLINE_FUNCTION double
bag_phi_avg( bag_params_t const& p, int const* axis, double const* lo, double const* hi
           , double const* x0, double t0, int const* ks, int nk )
{
    double xg[4], wg[4] ; bag_gauss4(xg, wg) ;
    int npt = 1 ;
    for ( int n = 0 ; n < p.dim ; ++n ) npt *= 4 ;
    double phi = 0. ;
    for ( int m = 0 ; m < npt ; ++m ) {
        double x[3] = {x0[0], x0[1], x0[2]}, t = t0, wgt = 1. ;
        for ( int n = 0, stride = npt/4 ; n < p.dim ; ++n, stride /= 4 ) {  // slot 0 varies slowest
            int const a = (m / stride) % 4 ;
            double const v = 0.5*(lo[n]+hi[n]) + 0.5*(hi[n]-lo[n])*xg[a] ;
            if ( axis[n] < 0 ) t = v ; else x[axis[n]] = v ;
            wgt *= 0.5 * wg[a] ;
        }
        phi += wgt * bag_phi_point(p, x, t, ks, nk) ;
    }
    return phi ;
}

//! Average of eps over the cell [lo,hi] at time t.
KOKKOS_INLINE_FUNCTION double
bag_eps_cell(bag_params_t const& p, double const* lo, double const* hi, double t, int const* ks, int nk)
{
    int const axis[3] = {0, 1, 2} ;
    return p.eps_s - (p.eps_s - p.eps_b) * bag_phi_avg(p, axis, lo, hi, lo, t, ks, nk) ;
}

//! Average of eps over [t0,t1] and over the face of the cell [lo,hi] normal to d at coordinate c.
KOKKOS_INLINE_FUNCTION double
bag_eps_face( bag_params_t const& p, int d, double c, double const* lo, double const* hi
            , double t0, double t1, int const* ks, int nk )
{
    int    axis[3] = {-1, 0, 0} ;
    double flo[3]  = {t0, 0., 0.}, fhi[3] = {t1, 0., 0.} ;
    for ( int e = 0, n = 1 ; e < p.dim ; ++e ) {
        if ( e == d ) continue ;
        axis[n] = e ; flo[n] = lo[e] ; fhi[n] = hi[e] ; ++n ;
    }
    double x0[3] = {lo[0], lo[1], lo[2]} ; x0[d] = c ;
    return p.eps_s - (p.eps_s - p.eps_b) * bag_phi_avg(p, axis, flo, fhi, x0, t0, ks, nk) ;
}

//! Bubble k over the box [lo,hi] (first dim coordinates) and the times [t0,t1], with the cutoff on:
//! 0 if phi_k = 0 throughout, 1 if phi_k = 1 throughout, 2 otherwise (or cutoff off).
KOKKOS_INLINE_FUNCTION int
bag_classify(bag_params_t const& p, int k, double const* lo, double const* hi, double t0, double t1)
{
    if ( p.s_c <= 0. ) return 2 ;
    double const R1 = p.v_w * fmax(0., t1 - p.bt[k]) ;
    if ( R1 <= 0. ) return 0 ;                              // not nucleated yet
    double const R0  = p.v_w * fmax(0., t0 - p.bt[k]) ;
    double const cut = p.s_c * p.w * (1. + 1e-10) ;         // slack for rounding of the quadrature points
    double const c[3] = {p.bx[k], p.by[k], p.bz[k]} ;
    double dmin2 = 0., dmax2 = 0. ;
    for ( int d = 0 ; d < p.dim ; ++d ) {
        double const h = 0.5 * (hi[d] - lo[d]) ;
        double dc = 0.5 * (lo[d] + hi[d]) - c[d] ;
        if ( p.per[d] ) dc -= p.L[d] * round(dc / p.L[d]) ;
        double const a = fabs(dc) ;
        double const dlo = ( p.per[d] and a + h > 0.5 * p.L[d] ) ? 0. : fmax(0., a - h) ;  // box may wrap
        dmin2 += dlo * dlo ; dmax2 += (a + h) * (a + h) ;
    }
    if ( sqrt(dmin2) - R1 >= cut ) return 0 ;               // outside by more than s_c w
    if ( sqrt(dmax2) - R0 <= -cut ) return 1 ;              // inside by more than s_c w (then also r + R >= s_c w)
    return 2 ;
}

/* ----------- sharp wall (w = 0): dim = 1, one bubble, exact averages ----------- */
//! Broken fraction of the segment [a,b] at time t: broken where |x - x_0| < R = v_w (t - t_0).
KOKKOS_INLINE_FUNCTION double
bag_sharp_fraction(bag_params_t const& p, double a, double b, double t)
{
    double const R = p.v_w * (t - p.bt[0]) ;
    if ( R <= 0. ) return 0. ;
    return fmax(0., fmin(b, p.bx[0] + R) - fmax(a, p.bx[0] - R)) / (b - a) ;
}

//! Fraction of the time interval [t0,t1] during which the point x is broken.
KOKKOS_INLINE_FUNCTION double
bag_sharp_time_fraction(bag_params_t const& p, double x, double t0, double t1)
{
    double const t_arr = p.bt[0] + fabs(x - p.bx[0]) / p.v_w ;
    return fmin(1., fmax(0., (t1 - fmax(t0, t_arr)) / (t1 - t0))) ;
}
/* ------------------------------------------------------------------------- */

/* ------------------------------- AMR ------------------------------------- */
//! Distance of x[3] from the center of bubble k: first dim coordinates, minimum image.
KOKKOS_INLINE_FUNCTION double
bag_center_dist(bag_params_t const& p, int k, double const* x)
{
    double const c[3] = {p.bx[k], p.by[k], p.bz[k]} ;
    double r2 = 0. ;
    for ( int d = 0 ; d < p.dim ; ++d ) {
        double dd = x[d] - c[d] ;
        if ( p.per[d] ) dd -= p.L[d] * round(dd / p.L[d]) ;
        r2 += dd*dd ;
    }
    return sqrt(r2) ;
}

//! True if x[3] lies within buf of a wall present at time t: |r_k - v_w (t - t_k)| < buf.
//! Also true before nucleation, at the site, once t_k - t < buf / v_w (pre-refinement).
//! Wall points deeper than buf inside another bubble are ignored (merged walls).
KOKKOS_INLINE_FUNCTION bool
bag_near_wall(bag_params_t const& p, double const* x, double t, double buf)
{
    for ( int k = 0 ; k < p.nb ; ++k ) {
        if ( fabs(bag_center_dist(p, k, x) - p.v_w * (t - p.bt[k])) >= buf ) continue ;
        bool swallowed = false ;
        for ( int j = 0 ; j < p.nb and !swallowed ; ++j )
            swallowed = j != k and bag_center_dist(p, j, x) < p.v_w * (t - p.bt[j]) - buf ;
        if ( !swallowed ) return true ;
    }
    return false ;
}

//! Adds the step-averaged sources -d_t eps (to tau) and +d_i eps (to S_i, i < dim)
//! over [t, t+dt], weighted by the RK stage factor dtfact.
void add_bag_source_terms( double const t, double const dt, double const dtfact
                         , var_array_t& new_state ) ;

//! Fills aux "phi" (cell-averaged broken fraction at the current time) if an output or reduction
//! is due at iter (iter < 0: always). No-op when the bag model is off.
void update_bag_phi( int64_t const iter = -1 ) ;

}

#endif /* GRACE_PHYSICS_HIGGSLESS_BAG_HH */
