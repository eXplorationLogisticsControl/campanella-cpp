#ifndef CAMPANELLA_HPP
#define CAMPANELLA_HPP

#include <array>
#include <string>
#include <tuple>
#include <vector>

#include "propagate/propagate_twobody.h"
#include "propagate/propagate_Nbody.h"
#include "propagate/propagate_NbodySRP.h"
#include "propagate/propagate_stm_Nbody.h"

namespace campanella {

// CSPICE's default error action is to print a traceback and exit the process.
// RETURN leaves the error flag set so callers can turn it into an exception.
void init_spice();

// Load a kernel into this library's CSPICE. spiceypy.furnsh does not.
// Calls init_spice. Kernels are not loaded until this is called.
void furnsh(const std::string& path);

/**
 * Convert a UTC calendar string to ephemeris seconds past J2000.
 *
 * Thin wrapper over CSPICE str2et_c in this library's CSPICE pool.
 * Throws std::runtime_error on SPICE failure.
 */
double str2et(const std::string& utc);

/**
 * Look up a state via CSPICE spkezr_c in this library's CSPICE pool.
 *
 * @param target target body, NAIF name or ID string (e.g. "-60000")
 * @param et ephemeris seconds past J2000
 * @param frame reference frame (e.g. "J2000")
 * @param abcorr aberration correction (e.g. "NONE")
 * @param observer observing body, NAIF name or ID string (e.g. "301")
 * @return Moon-centered-equivalent Cartesian state [x,y,z,vx,vy,vz] in km, km/s
 *
 * Throws std::runtime_error on SPICE failure.
 */
std::array<double, 6> spkezr(const std::string& target,
                             double et,
                             const std::string& frame,
                             const std::string& abcorr,
                             const std::string& observer);

/**
 * Look up body constants via CSPICE bodvrd_c in this library's CSPICE pool.
 *
 * @param name body name or NAIF ID string (e.g. "301")
 * @param item kernel variable item (e.g. "GM")
 * @param maxn maximum number of values to return (e.g. 1)
 * @return values returned by the kernel pool (e.g. GM in km^3/s^2)
 *
 * Throws std::runtime_error on SPICE failure or when no values are found.
 */
std::vector<double> bodvrd(const std::string& name, const std::string& item, int maxn);

/**
 * Open a new SPK file for writing (truncates an existing file).
 *
 * Thin wrapper over CSPICE spkopn_c. Throws std::runtime_error on failure.
 *
 * @return integer file handle for spk_write_type13 / spk_close
 */
int spk_open(const std::string& path);

/** Close an SPK file opened with spk_open. Throws on SPICE failure. */
void spk_close(int handle);

/**
 * Append one Type 13 segment (Hermite interpolation of discrete states;
 * epochs may be unequally spaced) via CSPICE spkw13_c.
 *
 * @param handle open SPK file handle from spk_open
 * @param body NAIF ID of the object (e.g. -700001)
 * @param center NAIF ID of the central body (e.g. 301)
 * @param frame reference frame (e.g. "J2000")
 * @param segid segment identifier (<= 40 characters)
 * @param degree degree of the Hermite polynomials (odd, 1..27; 3 = cubic)
 * @param states state vectors [x,y,z,vx,vy,vz] in km, km/s
 * @param epochs strictly increasing epochs (seconds past J2000); need at
 *        least (degree+1)/2 of them
 *
 * Throws std::runtime_error on SPICE failure or inconsistent input.
 */
void spk_write_type13(int handle, int body, int center, const std::string& frame,
                      const std::string& segid, int degree,
                      const std::vector<std::array<double, 6>>& states,
                      const std::vector<double>& epochs);

/**
 * Propagates a spacecraft using two-body equations of motion.
 *
 * @param GM gravitational parameter
 * @param reltol relative error tolerance, defaults to 1e-14
 * @param abstol absolute error tolerance, defaults to 1e-12
 */
struct PropagatorTwoBody {
    double GM;
    double reltol;
    double abstol;

    PropagatorTwoBody(double GM, double reltol = 1e-14, double abstol = 1e-12)
        : GM(GM), reltol(reltol), abstol(abstol) {}

    std::vector<std::tuple<double, double, double, double, double, double, double>> solve_ivp(
        const std::vector<double>& tspan,
        const std::vector<double>& y0) {
        return ::solve_ivp_twobody(tspan, y0, GM, reltol, abstol);
    }
};

/**
 * Propagates a spacecraft using N-body equations of motion.
 *
 * @param GM list of gravitational parameters of each body
 * @param BODIES list of NAIF names of each body
 * @param frame inertial reference frame
 * @param LU length unit
 * @param TU time unit
 * @param reltol relative error tolerance, defaults to 1e-14
 * @param abstol absolute error tolerance, defaults to 1e-12
 */
struct PropagatorNbody {
    std::vector<double> GM;
    std::vector<std::string> BODIES;
    std::string frame;
    double LU;
    double TU;
    double reltol;
    double abstol;

    PropagatorNbody(std::vector<double> GM,
                    std::vector<std::string> BODIES,
                    std::string frame,
                    double LU,
                    double TU,
                    double reltol = 1e-14,
                    double abstol = 1e-12)
        : GM(GM), BODIES(BODIES), frame(frame), LU(LU), TU(TU), reltol(reltol), abstol(abstol) {}

    std::vector<std::tuple<double, double, double, double, double, double, double>> solve_ivp(
        double et0,
        const std::vector<double>& tspan,
        const std::vector<double>& y0) {
        return ::solve_ivp_nbody(
            et0, tspan, y0, GM, BODIES, frame, LU, TU, reltol, abstol);
    }

    std::vector<std::tuple<double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double,
                           double, double, double, double, double, double>> solve_ivp_stm(
        double et0,
        const std::vector<double>& tspan,
        const std::vector<double>& y0) {
        return ::solve_ivp_stm_nbody(
            et0, tspan, y0, GM, BODIES, frame, LU, TU, reltol, abstol);
    }
};

/**
 * Propagates a spacecraft using N-body equations of motion with solar radiation pressure.
 *
 * @param GM list of gravitational parameters of each body
 * @param BODIES list of NAIF names of each body
 * @param frame inertial reference frame
 * @param A surface area of spacecraft
 * @param m mass of spacecraft
 * @param rhoS reflection rate of spacecraft
 * @param rhoD scattering rate of spacecraft
 * @param LU length unit
 * @param TU time unit
 * @param reltol relative error tolerance, defaults to 1e-14
 * @param abstol absolute error tolerance, defaults to 1e-12
 */
struct PropagatorNbodySrp {
    std::vector<double> GM;
    std::vector<std::string> BODIES;
    std::string frame;
    double A;
    double m;
    double rhoS;
    double rhoD;
    double LU;
    double TU;
    double reltol;
    double abstol;

    PropagatorNbodySrp(std::vector<double> GM,
                       std::vector<std::string> BODIES,
                       std::string frame,
                       double A,
                       double m,
                       double rhoS,
                       double rhoD,
                       double LU,
                       double TU,
                       double reltol = 1e-14,
                       double abstol = 1e-12)
        : GM(GM), BODIES(BODIES), frame(frame), A(A), m(m), rhoS(rhoS), rhoD(rhoD),
          LU(LU), TU(TU), reltol(reltol), abstol(abstol) {}

    std::vector<std::tuple<double, double, double, double, double, double, double>> solve_ivp(
        double et0,
        const std::vector<double>& tspan,
        const std::vector<double>& y0) {
        return ::solve_ivp_nbody_srp(
            et0, tspan, y0, GM, BODIES, frame, A, m, rhoS, rhoD, LU, TU, reltol, abstol);
    }
};

}  // namespace campanella

#endif  // CAMPANELLA_HPP
