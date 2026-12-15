/* Pointwise fusion for already validated optical packets. No simulation state. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef _WIN32
__declspec(dllexport)
#endif
int stationary_merge(size_t count, const float *a, const float *b, float far, float change,
                     float *depth, uint8_t *valid, uint32_t *counts, float *nearest)
{
    if (count == 0 || count > 1920u * 1440u || !a || !b || !depth || !valid ||
        !counts || !nearest || !(far > 0.f) || !(change > 0.f))
        return -1;
    uint32_t discarded = 0, different = 0;
    float minimum = INFINITY;
    int bad_mask = 0, bad_depth = 0;
    for (size_t i = 0; i < count; ++i) {
        const float u = a[i], v = b[i];
        /* The caller has checked that positive depth equals the validity bit. */
        if ((u == 0.f || u > far) && (v == 0.f || v > far)) {
            depth[i] = 0.f;
            valid[i] = 0;
            discarded += (u > 0.f || v > 0.f);
            if ((u > 0.f) != (v > 0.f)) {
                ++different;
                const float return_depth = u > v ? u : v;
                if (return_depth < minimum)
                    minimum = return_depth;
            }
        } else {
            bad_mask |= (u == 0.f || v == 0.f);
            bad_depth |= fabsf(u - v) > change;
            depth[i] = .5f * (u + v);
            valid[i] = 1;
        }
    }
    counts[0] = discarded;
    counts[1] = different;
    *nearest = minimum;
    return bad_mask ? 1 : (bad_depth ? 2 : 0);
}
