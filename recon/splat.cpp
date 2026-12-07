// Project isotropic 3D covariance into each camera and accumulate per-pixel samples.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#include <omp.h>

namespace {
constexpr int tile_size = 16;
constexpr double support = 3.0;


struct Gaussian {
    double u, v;
    double inverse_xx, inverse_xy, inverse_yy;
    int x0, x1, y0, y1;
    float depth;
    const uint8_t *color;
};

bool project(const float *xyz, const uint8_t *color, float radius,
             const double *K, const double *c2w, const double *frustum_norms,
             double near, int width, int height, Gaussian &g) {
    if (!(radius > 0) || !std::isfinite(radius))
        return false;
    const double dx = xyz[0] - c2w[3], dy = xyz[1] - c2w[7], dz = xyz[2] - c2w[11];
    const double z = c2w[2] * dx + c2w[6] * dy + c2w[10] * dz;
    if (!(z > near) || !std::isfinite(z))
        return false;
    const double x = (c2w[0] * dx + c2w[4] * dy + c2w[8] * dz) / z;
    const double y = (c2w[1] * dx + c2w[5] * dy + c2w[9] * dz) / z;
    if (!std::isfinite(x) || !std::isfinite(y))
        return false;
    const double a = K[0] * x + K[1] * y, b = K[3] * x + K[4] * y;
    g.u = a + K[2];
    g.v = b + K[5];

    // Reject a splat if its 3D support falls entirely outside a frustum plane.
    // Near that plane, the projection Jacobian can greatly overestimate the
    // screen extent of Gaussians centered far from the optical axis.
    const double angular_support = support * radius / z;
    if (g.u < -angular_support * frustum_norms[0]
            || g.u > width - 1 + angular_support * frustum_norms[1]
            || g.v < -angular_support * frustum_norms[2]
            || g.v > height - 1 + angular_support * frustum_norms[3])
        return false;

    // J Sigma J^T, where Sigma = radius^2 I. The analytic determinant
    // avoids cancellation for highly eccentric, off-axis projections.
    const double scale = (radius / z) * (radius / z);
    const double xx = scale * (K[0] * K[0] + K[1] * K[1] + a * a);
    const double xy = scale * (K[0] * K[3] + K[1] * K[4] + a * b);
    const double yy = scale * (K[3] * K[3] + K[4] * K[4] + b * b);
    const double focal_det = K[0] * K[4] - K[1] * K[3];
    const double det = scale * scale * focal_det * focal_det * (1 + x * x + y * y);
    if (!(det > 0) || !std::isfinite(det))
        return false;
    const double extent_x = support * std::sqrt(xx), extent_y = support * std::sqrt(yy);
    const double x0 = std::max(0.0, std::ceil(g.u - extent_x));
    const double y0 = std::max(0.0, std::ceil(g.v - extent_y));
    const double x1 = std::min(double(width - 1), std::floor(g.u + extent_x));
    const double y1 = std::min(double(height - 1), std::floor(g.v + extent_y));
    if (x0 > x1 || y0 > y1)
        return false;
    g.inverse_xx = yy / det;
    g.inverse_xy = -xy / det;
    g.inverse_yy = xx / det;
    g.x0 = int(x0);
    g.x1 = int(x1);
    g.y0 = int(y0);
    g.y1 = int(y1);
    g.depth = static_cast<float>(z);
    g.color = color;
    return true;
}

struct Pixel {
    float rgb[3], sum_weight;
};

void render_tile(const std::vector<Gaussian> &projected, const std::vector<int> &indices,
                 int left, int top, int width, int height, uint8_t *rgb) {
    Pixel pixels[tile_size * tile_size]{};
    const int right = std::min(left + tile_size, width), bottom = std::min(top + tile_size, height);
    for (const int index : indices) {
        const Gaussian &g = projected[index];
        const int x0 = std::max(left, g.x0), x1 = std::min(right - 1, g.x1);
        const int y0 = std::max(top, g.y0), y1 = std::min(bottom - 1, g.y1);
        for (int y = y0; y <= y1; ++y) {
            const double dy = y - g.v;
            const double cross = 2 * dy * g.inverse_xy;
            const double vertical = dy * dy * g.inverse_yy;
            for (int x = x0; x <= x1; ++x) {
                Pixel &p = pixels[(y - top) * tile_size + x - left];
                if (p.sum_weight >= 0.9999f)
                    continue;
                const double dx = x - g.u;
                const double squared = (dx * g.inverse_xx + cross) * dx + vertical;
                if (squared > support * support)
                    continue;
                const float kernel = std::exp(static_cast<float>(-0.5 * std::max(0.0, squared)));
                const float weight = (1 - p.sum_weight) * kernel;
                p.sum_weight += weight;
                for (int c = 0; c < 3; ++c)
                    p.rgb[c] += weight * g.color[c];
            }
        }
    }
    for (int y = top; y < bottom; ++y) {
        for (int x = left; x < right; ++x) {
            const Pixel &p = pixels[(y - top) * tile_size + x - left];
            const std::size_t i = std::size_t(y) * width + x;
            for (int c = 0; c < 3; ++c)
                rgb[3 * i + c] = static_cast<uint8_t>(std::clamp(std::lround(p.rgb[c]), 0L, 255L));
        }
    }
}
void rasterize_impl(int count, const float *xyz, const uint8_t *color, const float *radius,
                    const double *K, const double *c2w, double near, int height, int width,
                    uint8_t *rgb) {
    const double frustum_norms[] = {
        std::hypot(K[0], K[1], K[2]), std::hypot(K[0], K[1], K[2] - (width - 1)),
        std::hypot(K[3], K[4], K[5]), std::hypot(K[3], K[4], K[5] - (height - 1)),
    };
    std::vector<Gaussian> projected;
    projected.reserve(count);
    for (int i = 0; i < count; ++i) {
        Gaussian g;
        const std::size_t offset = std::size_t(i) * 3;
        if (project(xyz + offset, color + offset, radius[i], K, c2w, frustum_norms, near, width, height, g))
            projected.push_back(g);
    }
    std::vector<int> order(projected.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) {
        return projected[i].depth < projected[j].depth;
    });
    const int nx = (width - 1) / tile_size + 1, ny = (height - 1) / tile_size + 1;
    std::vector<std::vector<int>> bins(nx * ny);
    for (int i : order) {
        const auto &g = projected[i];
        for (int ty = g.y0 / tile_size; ty <= g.y1 / tile_size; ++ty)
            for (int tx = g.x0 / tile_size; tx <= g.x1 / tile_size; ++tx)
                bins[ty * nx + tx].push_back(i);
    }
    const int threads = std::min({4, nx * ny, omp_get_max_threads()});
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
    for (int tile = 0; tile < nx * ny; ++tile)
        render_tile(projected, bins[tile], (tile % nx) * tile_size,
                             (tile / nx) * tile_size, width, height, rgb);
}
} // namespace

extern "C" int rasterize(int count, const float *xyz, const uint8_t *color, const float *radius,
                         const double *K, const double *c2w, double near, int height, int width,
                         uint8_t *rgb) noexcept {
    try {
        rasterize_impl(count, xyz, color, radius, K, c2w, near, height, width, rgb);
        return 0;
    } catch (...) {
        return 1;
    }
}
