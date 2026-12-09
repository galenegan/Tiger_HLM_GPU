// Host-side checks of the hillslope sediment yield code (no GPU needed):
//   1. Rate functions against hand-computed values
//   2. Runoff5::rhs: gates, independence of the water derivatives, linearity in sed_kf/sed_kd
//   3. compute_sediment_rates: rates, clamping, mass closure
//   4. loadSpatialParams: optional sediment columns, defaults, rejection of bad values
//   5. write_sediment_yield_netcdf: read back
//   6. load_initial_from_final_nc_serial: restart from a file without the sediment state
//
// Build and run: make check-sediment

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <netcdf.h>

#include "models/model_Runoff5.hpp"
#include "I_O/parameters_loader.hpp"
#include "stream.hpp"                 // before output_series.hpp, which uses Stream
#include "I_O/output_series.hpp"
#include "I_O/sediment_rates.hpp"

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
    std::printf("  [%s] %s\n", ok ? "pass" : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

static bool close_rel(double a, double b, double rel) {
    return std::fabs(a - b) <= rel * std::fmax(std::fabs(a), std::fabs(b));
}

static SpatialParams base_params() {
    SpatialParams p{};
    p.stream = 1; p.next_stream = -1;
    p.c1 = 0.001 / 60.0;
    p.infil = 4 * p.c1; p.perco = 1.6 * p.c1;
    p.Hu = 0.178; p.lat = 40.3; p.lon = -74.8;
    p.sw = 0.11; p.ss = 0.33; p.n_mann = 0.1; p.slope = 0.02;
    p.L = 330.0; p.A_i = 112000.0; p.A_h = 112000.0;
    p.alpha3 = 2 * 1440.0; p.alpha4 = 55 * 1440.0;
    p.melt_f = 3.7 / 1440.0 / 1000.0; p.temp_thr = 0.0;
    p.sed_kf = 0.0; p.sed_kd = 0.0; p.sed_beta = 1.5; p.sed_b = 2.0;
    return p;
}

// Water/temperature state with a wet surface store, no snow, static tank full
static std::array<double, Runoff5::N_EQ> wet_state(double h_surf, double h_snow) {
    return {h_snow, 0.178, h_surf, 0.05, 0.01, 10.0, 10.0, 0.0, 0.0, 0.0};
}

static std::array<double, Runoff5::N_EQ> eval_rhs(const SpatialParams& p,
                                                  const std::array<double, Runoff5::N_EQ>& y,
                                                  float rain_mmhr, float temp_c) {
    std::array<double, Runoff5::N_EQ> dydt{};
    float F[2] = {rain_mmhr, temp_c};
    Runoff5::rhs(1000.0, y.data(), dydt.data(), Runoff5::N_EQ, 0, &p, F, 2);
    return dydt;
}

static void check_rate_functions() {
    std::printf("1. Rate functions\n");
    using namespace HillslopeErosion;
    // tau = 1000 * 9.81 * 0.002 * 0.05 = 0.981 Pa
    const double tau = 0.981;
    check(close_rel(flow_detachment(0.002, 0.05, 1.0, 1.5), std::pow(tau, 1.5) / 60.0, 1e-14),
          "flow, beta 1.5: (k_f/60) tau^1.5 with tau = rho g h S = 0.981 Pa");
    check(close_rel(flow_detachment(0.002, 0.05, 3.0, 2.5), 3.0 * std::pow(tau, 2.5) / 60.0, 1e-14),
          "flow, beta 2.5, k_f 3");
    check(flow_detachment(0.0, 0.05, 1.0, 1.5) == 0.0 && flow_detachment(0.002, 0.0, 1.0, 1.5) == 0.0 &&
          flow_detachment(0.002, 0.05, 0.0, 1.5) == 0.0,
          "flow is 0 for zero depth, slope or coefficient");
    // KE(10 mm/h) = 8.95 + 8.44 = 17.39 J m-2 mm-1; 1e-3/60 * 2 * 17.39 * 10 * exp(-2 * 1)
    const double er = 1e-3 / 60.0 * 2.0 * 17.39 * 10.0 * std::exp(-2.0);
    check(close_rel(splash_detachment(10.0, 0.001, 2.0, 2.0), er, 1e-12),
          "splash, I 10 mm/h, h 1 mm, k_d 2 g/J, b 2/mm");
    check(splash_detachment(0.05, 0.0, 2.0, 2.0) == 0.0,
          "splash is 0 where KE(I) < 0 (I below 10^(-8.95/8.44) = 0.087 mm/h)");
    check(splash_detachment(0.0, 0.0, 2.0, 2.0) == 0.0, "splash is 0 without rain");
}

static void check_rhs() {
    std::printf("2. Runoff5::rhs\n");
    SpatialParams off = base_params();
    SpatialParams on = base_params();
    on.sed_kf = 1.0; on.sed_kd = 2.0;
    SpatialParams on2 = on;
    on2.sed_kf = 2.0; on2.sed_kd = 4.0;

    const auto y = wet_state(0.003, 0.0);
    const auto d_off = eval_rhs(off, y, 10.0f, 5.0f);
    const auto d_on = eval_rhs(on, y, 10.0f, 5.0f);
    const auto d_on2 = eval_rhs(on2, y, 10.0f, 5.0f);

    check(d_off[Runoff5::STATE_SED_YIELD] == 0.0, "zero coefficients give exactly zero yield rate");
    bool same = true;
    for (int i = 0; i < Runoff5::STATE_SED_YIELD; ++i) same = same && (d_off[i] == d_on[i]);
    check(same, "water and temperature derivatives are bitwise unchanged by the sediment coefficients");
    check(d_on2[Runoff5::STATE_SED_YIELD] == 2.0 * d_on[Runoff5::STATE_SED_YIELD],
          "doubling sed_kf and sed_kd doubles the yield rate exactly");

    const double expect = HillslopeErosion::flow_detachment(0.003, 0.02, 1.0, 1.5) +
                          HillslopeErosion::splash_detachment(10.0, 0.003, 2.0, 2.0);
    check(close_rel(d_on[Runoff5::STATE_SED_YIELD], expect, 1e-14),
          "rain above the temperature threshold: rate = E_F + E_R");

    const auto d_cold = eval_rhs(on, y, 10.0f, -5.0f);
    check(close_rel(d_cold[Runoff5::STATE_SED_YIELD],
                    HillslopeErosion::flow_detachment(0.003, 0.02, 1.0, 1.5), 1e-14),
          "precipitation as snow (temperature below t_thres): no splash term");

    const auto d_snow = eval_rhs(on, wet_state(0.003, 0.01), 10.0f, 5.0f);
    check(d_snow[Runoff5::STATE_SED_YIELD] == 0.0, "snowpack present: zero yield");

    const auto d_dry = eval_rhs(on, wet_state(0.0, 0.0), 10.0f, 5.0f);
    check(d_dry[Runoff5::STATE_SED_YIELD] == 0.0, "no surface water (no overland outflow): zero yield");

    SpatialParams flat = on;
    flat.slope = 0.0;
    const auto d_flat = eval_rhs(flat, y, 10.0f, 5.0f);
    check(d_flat[Runoff5::STATE_SED_YIELD] == 0.0, "zero hillslope slope (no overland outflow): zero yield");
}

static void check_rates() {
    std::printf("3. compute_sediment_rates\n");
    // 2 systems, 4 query times (3 bins), 10 states; cumulative kg m-2 in state 9
    const int ns = 2, nq = 4, ne = Runoff5::N_EQ, k = Runoff5::STATE_SED_YIELD;
    std::vector<float> dense(static_cast<size_t>(ns) * nq * ne, 0.0f);
    const float c0[nq] = {0.0f, 0.5f, 0.5f, 2.0f};
    const float c1[nq] = {0.0f, 1.0f, 0.9999f, 3.0f};  // one small decrease
    for (int t = 0; t < nq; ++t) {
        dense[(0 * nq + t) * ne + k] = c0[t];
        dense[(1 * nq + t) * ne + k] = c1[t];
    }
    const std::vector<double> times = {0.0, 60.0, 120.0, 150.0};
    SedimentRates r = compute_sediment_rates(dense, ns, nq, ne, k, times);
    check(r.rate.size() == 6, "nq - 1 bins per system");
    check(r.rate[0] == 0.5f && r.rate[1] == 0.0f && r.rate[2] == 3.0f,
          "rates are increments over bin length in hours (30-min last bin: 1.5 kg m-2 -> 3 kg m-2 hr-1)");
    check(r.rate[4] == 0.0f && close_rel(r.clamped, 1.0 - (double)0.9999f, 1e-12),
          "a negative increment is set to 0 and reported as clamped");
    double summed = 0.0;
    for (int t = 0; t < nq - 1; ++t) summed += r.rate[t] * (times[t + 1] - times[t]) / 60.0;
    check(close_rel(summed, 2.0, 1e-7), "sum of rate x interval equals the chunk-end cumulative");
}

static std::string write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    f << text;
    return path;
}

static void check_params(const std::string& dir) {
    std::printf("4. loadSpatialParams\n");
    const std::string head =
        "stream,next_stream,length_km,area_sqkm,centroid_lon,centroid_lat,hu,i2,i3,sw,ss,n,slope,res_ss,res_gw,melt,t_thres";
    const std::string row = "11,12,0.33,0.112,-74.8,40.3,178,4,1.6,0.11,0.33,0.1,0.02,2,55,3.7,0";

    auto p0 = loadSpatialParams(write_text(dir + "/p0.csv", head + "\n" + row + "\n"));
    check(p0.size() == 1 && p0[0].sed_kf == 0.0 && p0[0].sed_kd == 0.0 &&
          p0[0].sed_beta == 1.5 && p0[0].sed_b == 2.0,
          "no sediment columns: defaults 0, 0, 1.5, 2.0");

    auto p1 = loadSpatialParams(write_text(dir + "/p1.csv",
        head + ",sed_kf,sed_kd,sed_beta,sed_b\n" + row + ",0.25,1.5,2.5,1.0\n"));
    check(p1.size() == 1 && p1[0].sed_kf == 0.25 && p1[0].sed_kd == 1.5 &&
          p1[0].sed_beta == 2.5 && p1[0].sed_b == 1.0,
          "sediment columns read");

    auto p2 = loadSpatialParams(write_text(dir + "/p2.csv",
        head + ",sed_kf,sed_beta\n" + row + ", ,2.0\n"));
    check(p2.size() == 1 && p2[0].sed_kf == 0.0 && p2[0].sed_beta == 2.0,
          "blank cell takes the default");

    for (const char* bad : {"-1", "nan", "0.3abc", "inf"}) {
        bool threw = false;
        try {
            loadSpatialParams(write_text(dir + "/p3.csv",
                head + ",sed_kf\n" + row + "," + bad + "\n"));
        } catch (const std::runtime_error& e) {
            threw = true;
        }
        check(threw, std::string("sed_kf = ") + bad + " is rejected");
    }
}

static void check_netcdf(const std::string& dir) {
    std::printf("5. write_sediment_yield_netcdf\n");
    const std::string path = dir + "/sediment_test.nc";
    const uint32_t ids[2] = {101, 202};
    const double qt[4] = {0.0, 60.0, 120.0, 180.0};
    const float rate[6] = {0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
    write_sediment_yield_netcdf(path, rate, qt, ids, 2, 3, "2017-01-01T00:00:00Z");

    int ncid, vid, bid, sid;
    bool ok = nc_open(path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR;
    check(ok, "file opens");
    if (!ok) return;
    float back[6];
    double tb[6], tv[3];
    unsigned int sys[2];
    nc_inq_varid(ncid, "sed_yield", &vid);
    nc_inq_varid(ncid, "time_bnds", &bid);
    nc_inq_varid(ncid, "system", &sid);
    nc_get_var_float(ncid, vid, back);
    nc_get_var_double(ncid, bid, tb);
    int tid;
    nc_inq_varid(ncid, "time", &tid);
    nc_get_var_double(ncid, tid, tv);
    nc_get_var_uint(ncid, sid, sys);
    char units[64] = {0};
    nc_get_att_text(ncid, vid, "units", units);
    nc_close(ncid);
    check(std::memcmp(back, rate, sizeof(rate)) == 0, "sed_yield(system, time) round-trips");
    check(tv[0] == 60.0 && tv[2] == 180.0 && tb[0] == 0.0 && tb[1] == 60.0 && tb[5] == 180.0,
          "time is the interval end; time_bnds holds start and end");
    check(sys[0] == 101 && sys[1] == 202, "system IDs");
    check(std::string(units) == "kg m-2 hr-1", "units kg m-2 hr-1");
}

static void check_restart(const std::string& dir) {
    std::printf("6. load_initial_from_final_nc_serial\n");
    const std::string path = dir + "/final_9.nc";
    const int n_old = Runoff5::N_EQ - 1;
    std::vector<double> y(n_old);
    for (int i = 0; i < n_old; ++i) y[i] = 0.1 * (i + 1);
    const uint32_t id = 11;
    std::vector<int> states(n_old);
    for (int i = 0; i < n_old; ++i) states[i] = i;
    write_final_netcdf(path, y.data(), &id, states.data(), 1, n_old);

    SpatialParams p = base_params();
    p.stream = 11;
    std::array<double, Runoff5::N_EQ> y0;
    y0.fill(-1.0);
    std::vector<Stream<Runoff5>> streams{Stream<Runoff5>(p, y0)};
    load_initial_from_final_nc_serial(path, streams);
    bool ok = true;
    for (int i = 0; i < n_old; ++i) ok = ok && streams[0].y0[i] == y[i];
    check(ok && streams[0].y0[Runoff5::STATE_SED_YIELD] == 0.0,
          "a 9-variable final file restarts all water states; the sediment state starts at 0");
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    check_rate_functions();
    check_rhs();
    check_rates();
    check_params(dir);
    check_netcdf(dir);
    check_restart(dir);
    std::printf("%s: %d failure(s)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
}
