// Optional CPU acceleration for the clean-only weighted rank calculation.
// This source consumes measured scalar observations and resampling counts only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void clean_weighted_stats(
    const double* x, const double* y, const double* times,
    const std::uint8_t* mask, const std::int32_t* weights,
    int blocks, int photos, int reps, int workers,
    float* rho, float* median
) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    #pragma omp parallel num_threads(workers)
    {
        std::vector<int> order(photos), active(photos);
        std::vector<std::int32_t> rx(photos * reps), ry(photos * reps);
        std::vector<std::int32_t> cumulative(reps), group(reps), n(reps);
        std::vector<std::int32_t> covariance(reps), xv(reps), yv(reps);
        std::vector<double> lower(reps), upper(reps);
        #pragma omp for schedule(dynamic, 16)
        for (int b = 0; b < blocks; ++b) {
            const double* xx = x + static_cast<long long>(b) * photos;
            const double* yy = y + static_cast<long long>(b) * photos;
            const double* tt = times + static_cast<long long>(b) * photos;
            const std::uint8_t* mm = mask + static_cast<long long>(b) * photos;
            int nactive = 0;
            for (int p = 0; p < photos; ++p)
                if (mm[p]) active[nactive++] = p;
            auto rank2 = [&](const double* v, std::vector<std::int32_t>& r) {
                std::copy_n(active.begin(), nactive, order.begin());
                std::sort(order.begin(), order.begin() + nactive,
                          [&](int a, int c) { return v[a] < v[c]; });
                std::fill(cumulative.begin(), cumulative.end(), 0);
                for (int i = 0; i < nactive;) {
                    int j = i + 1;
                    while (j < nactive && v[order[j]] == v[order[i]]) ++j;
                    std::fill(group.begin(), group.end(), 0);
                    for (int p = i; p < j; ++p) {
                        const auto* w = weights + order[p] * reps;
                        for (int k = 0; k < reps; ++k) group[k] += w[k];
                    }
                    for (int p = i; p < j; ++p) {
                        auto* rr = r.data() + order[p] * reps;
                        for (int k = 0; k < reps; ++k)
                            rr[k] = 2 * cumulative[k] + group[k];
                    }
                    for (int k = 0; k < reps; ++k) cumulative[k] += group[k];
                    i = j;
                }
            };
            rank2(xx, rx);
            rank2(yy, ry);
            n = cumulative;
            std::fill(covariance.begin(), covariance.end(), 0);
            std::fill(xv.begin(), xv.end(), 0);
            std::fill(yv.begin(), yv.end(), 0);
            for (int i = 0; i < nactive; ++i) {
                int p = active[i];
                const auto* w = weights + p * reps;
                const auto* rank_x = rx.data() + p * reps;
                const auto* rank_y = ry.data() + p * reps;
                for (int k = 0; k < reps; ++k) {
                    auto a = rank_x[k] - n[k], c = rank_y[k] - n[k];
                    covariance[k] += w[k] * a * c;
                    xv[k] += w[k] * a * a;
                    yv[k] += w[k] * c * c;
                }
            }
            // The release's class-stratified resamples total at most 50,
            // so the integer centered-rank sums fit comfortably in int32.
            for (int k = 0; k < reps; ++k) {
                auto at = static_cast<long long>(b) * reps + k;
                if (xv[k] == 0 || yv[k] == 0)
                    rho[at] = nan;
                else
                    rho[at] = static_cast<float>(static_cast<double>(covariance[k]) /
                                std::sqrt(static_cast<double>(xv[k]) * yv[k]));
            }
            std::copy_n(active.begin(), nactive, order.begin());
            std::sort(order.begin(), order.begin() + nactive,
                      [&](int a, int c) { return tt[a] < tt[c]; });
            std::fill(cumulative.begin(), cumulative.end(), 0);
            std::fill(lower.begin(), lower.end(), 0.0);
            std::fill(upper.begin(), upper.end(), 0.0);
            for (int i = 0; i < nactive; ++i) {
                int p = order[i];
                const auto* w = weights + p * reps;
                const double val = tt[p];
                for (int k = 0; k < reps; ++k) {
                    auto before = cumulative[k], after = before + w[k];
                    int low = (n[k] - 1)/2, high = n[k]/2;
                    if (before <= low && after > low) lower[k] = val;
                    if (before <= high && after > high) upper[k] = val;
                    cumulative[k] = after;
                }
            }
            for (int k = 0; k < reps; ++k)
                median[static_cast<long long>(b) * reps + k] =
                    n[k] ? static_cast<float>((lower[k] + upper[k]) / 2.0) : nan;
        }
    }
}
