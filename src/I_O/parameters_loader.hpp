#pragma once
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// SpatialParams
// ─────────────────────────────────────────────────────────────────────────────
// Holds all of the per‐stream, spatially varying parameters that Model204::rhs
// expects.  The CSV must have these columns (case‐sensitive):
//
//   stream,next_stream,
//   c1,infil,perco,Hu,lat,sw,ss,
//   n_mann,slope,L,A_h,alpha3,alpha4,
//   melt_f,temp_thr
//
// Optional sediment columns (blank or absent cells take the default):
//   sed_kf (0), sed_kd (0), sed_beta (1.5), sed_b (2.0)
//
// where `stream` and `next_stream` are integer IDs, and the rest are doubles.
// ─────────────────────────────────────────────────────────────────────────────
struct SpatialParams {
    long   stream;
    long   next_stream;
    double c1;
    double infil;
    double perco;
    double Hu;
    double lat;
    double lon;
    double sw;
    double ss;
    double n_mann;
    double slope;
    double L;
    double A_i;  
    double A_h;
    double alpha3;
    double alpha4;
    double melt_f;
    double temp_thr;
    // Hillslope sediment yield (models/hillslope_erosion.hpp). Optional CSV columns; the
    // defaults (sed_kf = sed_kd = 0) give zero yield. This struct is sent between ranks and
    // to the device as raw bytes, so new members go at the end.
    double sed_kf;    // overland-flow coefficient [kg m-2 h-1 Pa^-sed_beta]
    double sed_kd;    // splash detachability [g J-1]
    double sed_beta;  // shear-stress exponent [-]
    double sed_b;     // splash depth-attenuation exponent [mm-1]
};


// ─────────────────────────────────────────────────────────────────────────────
// loadSpatialParams
// ─────────────────────────────────────────────────────────────────────────────
// Reads `csv_path` (must be UTF‐8, with comma separators, and a header row as above)
// and returns a vector of SpatialParams, one per data row.
// Throws std::runtime_error on I/O or parse errors.
// ─────────────────────────────────────────────────────────────────────────────
std::vector<SpatialParams> loadSpatialParams(const std::string& csv_path);