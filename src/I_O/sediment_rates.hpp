#pragma once
// I_O/sediment_rates.hpp
//
// Hillslope sediment yield rates per output bin from the dense cumulative sediment state.
// Host-only, no CUDA dependency.

#include <cmath>
#include <cstddef>
#include <vector>

struct SedimentRates {
    std::vector<float> rate;    // [ns * (nq - 1)], kg m-2 hr-1; bin t is (time[t], time[t+1]]
    double max_rate = 0.0;      // kg m-2 hr-1
    double clamped = 0.0;       // kg m-2, summed over systems: negative bin increments set to 0
    long long n_bad_bins = 0;   // bins with a non-finite increment or a non-positive length (set to 0)
};

// Bin increments are differences of consecutive cumulative values, so their sum over a
// chunk equals the last cumulative value minus the first, apart from `clamped`. There is
// no jitter threshold: any threshold would remove mass.
//
// @param dense        [ns * nq * n_eq] cumulative states, index (s * nq + t) * n_eq + k
// @param query_times  [nq] minutes
// @param idx          index of the cumulative sediment yield state [kg m-2]
inline SedimentRates compute_sediment_rates(const std::vector<float>& dense,
                                            int ns, int nq, int n_eq, int idx,
                                            const std::vector<double>& query_times)
{
    SedimentRates out;
    const int nbins = nq > 1 ? nq - 1 : 0;
    out.rate.assign(static_cast<size_t>(ns) * static_cast<size_t>(nbins), 0.0f);
    if (ns <= 0 || nbins == 0 || idx < 0 || idx >= n_eq) return out;
    if (dense.size() < static_cast<size_t>(ns) * nq * n_eq) return out;
    if (query_times.size() < static_cast<size_t>(nq)) return out;

    auto at = [&](int s, int t) {
        return static_cast<double>(dense[(static_cast<size_t>(s) * nq + t) * n_eq + idx]);
    };

    for (int s = 0; s < ns; ++s) {
        for (int t = 1; t < nq; ++t) {
            const double dt_hr = (query_times[t] - query_times[t - 1]) / 60.0;
            const double a = at(s, t - 1);
            const double b = at(s, t);
            double d = b - a;
            if (!std::isfinite(d) || !(dt_hr > 0.0)) {
                ++out.n_bad_bins;
                d = 0.0;
            } else if (d < 0.0) {
                out.clamped += -d;
                d = 0.0;
            }
            const double r = d / (dt_hr > 0.0 ? dt_hr : 1.0);
            out.rate[static_cast<size_t>(s) * nbins + (t - 1)] = static_cast<float>(r);
            if (r > out.max_rate) out.max_rate = r;
        }
    }
    return out;
}
