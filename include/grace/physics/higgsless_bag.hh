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

struct bag_params_t {
    bool   enabled ;
    double x_n, t_n ;   //!< nucleation point and time (planar bubble)
    double v_w ;        //!< wall speed
    double eps_s ;      //!< vacuum energy, symmetric phase
    double eps_b ;      //!< vacuum energy, broken phase
    double w ;          //!< wall width (tanh profile); 0 = sharp wall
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

//! Adds the step-averaged sources -d_t eps (to tau) and +d_x eps (to S_x)
//! over [t, t+dt], weighted by the RK stage factor dtfact.
void add_bag_source_terms( double const t, double const dt, double const dtfact
                         , var_array_t& new_state ) ;

}

#endif /* GRACE_PHYSICS_HIGGSLESS_BAG_HH */
