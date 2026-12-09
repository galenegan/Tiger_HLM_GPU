#pragma once
// models/hillslope_erosion.hpp
//
// Hillslope sediment yield rates per unit hillslope area, in kg m-2 min-1 (the ODE's time unit).
//
//   Overland-flow term (ANSWERS form, Jeong et al. 2011, Trans. ASABE 54(5), eqs. 4a-4b):
//     E_F = (k_f / 60) tau^beta,   tau = rho_w g h_surf S   [Pa]
//     k_f in kg m-2 h-1 Pa^-beta, one coefficient per hillslope.
//
//   Raindrop-splash term (EUROSEM, Morgan et al. 1998, eqs. 27 and 29):
//     E_R = (1e-3 / 60) k_d KE(I) I exp(-b h_mm),   KE(I) = max(0, 8.95 + 8.44 log10 I)
//     k_d in g J-1, I rainfall intensity in mm h-1, KE in J m-2 mm-1, h_mm surface water depth in mm.

#include <cmath>

namespace HillslopeErosion {

constexpr double RHO_W = 1000.0;  // water density [kg m-3]
constexpr double G     = 9.81;    // gravitational acceleration [m s-2]

// Overland-flow detachment [kg m-2 min-1]
// @param h_surf  Surface-store depth [m]
// @param slope   Hillslope slope [m/m]
// @param kf      Flow coefficient [kg m-2 h-1 Pa^-beta]
// @param beta    Shear-stress exponent [-]
__host__ __device__ inline double flow_detachment(double h_surf, double slope,
                                                  double kf, double beta)
{
    if (!(kf > 0.0) || !(h_surf > 0.0) || !(slope > 0.0)) return 0.0;
    const double tau = RHO_W * G * h_surf * slope;
    const double tau_beta = (beta == 1.5) ? tau * sqrt(tau) : pow(tau, beta);
    return kf * tau_beta / 60.0;
}

// Raindrop-splash detachment [kg m-2 min-1]
// @param rain_mmhr  Rainfall intensity [mm h-1]
// @param h_surf     Surface-store depth [m]
// @param kd         Soil detachability [g J-1]
// @param b          Depth-attenuation exponent [mm-1]
__host__ __device__ inline double splash_detachment(double rain_mmhr, double h_surf,
                                                    double kd, double b)
{
    if (!(kd > 0.0) || !(rain_mmhr > 0.0)) return 0.0;
    const double ke = fmax(0.0, 8.95 + 8.44 * log10(rain_mmhr));
    return (1e-3 / 60.0) * kd * ke * rain_mmhr * exp(-b * 1000.0 * h_surf);
}

} // namespace HillslopeErosion
