/*
 * Fulcrum hot-path SIMD geometry kernels (C11 + ARM64 NEON intrinsics).
 * Zero heap allocations, zero branches in inner loops, portable scalar fallback.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define FULCRUM_HAS_NEON 1
#else
#define FULCRUM_HAS_NEON 0
#endif

static inline float scalar_point_capsule_dist(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float r
) {
    float abx = bx - ax, aby = by - ay, abz = bz - az;
    float apx = px - ax, apy = py - ay, apz = pz - az;
    float ab_len2 = abx * abx + aby * aby + abz * abz;
    float t = (ab_len2 > 1e-12f) ? ((apx * abx + apy * aby + apz * abz) / ab_len2) : 0.0f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    float dx = apx - t * abx;
    float dy = apy - t * aby;
    float dz = apz - t * abz;
    return sqrtf(dx * dx + dy * dy + dz * dz) - r;
}

/*
 * Vectorized minimum signed distance from a 3D point cloud (SoA) to a set of capsules.
 * Writes the index of the worst (closest) capsule into *out_worst_capsule.
 */
float fulcrum_cloud_capsules_min_dist_f32(
    const float* pts_x,
    const float* pts_y,
    const float* pts_z,
    size_t n_pts,
    const float* ax,
    const float* ay,
    const float* az,
    const float* bx,
    const float* by,
    const float* bz,
    const float* rad,
    size_t n_caps,
    uint32_t* out_worst_capsule
) {
    float best_dist = FLT_MAX;
    uint32_t worst_cap = 0;

    for (size_t c = 0; c < n_caps; ++c) {
        const float c_ax = ax[c], c_ay = ay[c], c_az = az[c];
        const float abx = bx[c] - c_ax;
        const float aby = by[c] - c_ay;
        const float abz = bz[c] - c_az;
        const float ab_len2 = abx * abx + aby * aby + abz * abz;
        const float inv_len2 = (ab_len2 > 1e-12f) ? (1.0f / ab_len2) : 0.0f;
        const float c_r = rad[c];
        float cap_min_d2 = FLT_MAX;

        size_t i = 0;
#if FULCRUM_HAS_NEON
        const float32x4_t v_ax = vdupq_n_f32(c_ax);
        const float32x4_t v_ay = vdupq_n_f32(c_ay);
        const float32x4_t v_az = vdupq_n_f32(c_az);
        const float32x4_t v_abx = vdupq_n_f32(abx);
        const float32x4_t v_aby = vdupq_n_f32(aby);
        const float32x4_t v_abz = vdupq_n_f32(abz);
        const float32x4_t v_inv = vdupq_n_f32(inv_len2);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        float32x4_t v_min_d2 = vdupq_n_f32(FLT_MAX);

        for (; i + 4 <= n_pts; i += 4) {
            float32x4_t apx = vsubq_f32(vld1q_f32(pts_x + i), v_ax);
            float32x4_t apy = vsubq_f32(vld1q_f32(pts_y + i), v_ay);
            float32x4_t apz = vsubq_f32(vld1q_f32(pts_z + i), v_az);

            float32x4_t dot = vmulq_f32(apx, v_abx);
            dot = vfmaq_f32(dot, apy, v_aby);
            dot = vfmaq_f32(dot, apz, v_abz);

            float32x4_t t = vmulq_f32(dot, v_inv);
            t = vmaxq_f32(v_zero, vminq_f32(v_one, t));

            float32x4_t dx = vfmsq_f32(apx, t, v_abx);
            float32x4_t dy = vfmsq_f32(apy, t, v_aby);
            float32x4_t dz = vfmsq_f32(apz, t, v_abz);

            float32x4_t d2 = vmulq_f32(dx, dx);
            d2 = vfmaq_f32(d2, dy, dy);
            d2 = vfmaq_f32(d2, dz, dz);
            v_min_d2 = vminq_f32(v_min_d2, d2);
        }
        cap_min_d2 = vminvq_f32(v_min_d2);
#endif
        for (; i < n_pts; ++i) {
            float apx = pts_x[i] - c_ax;
            float apy = pts_y[i] - c_ay;
            float apz = pts_z[i] - c_az;
            float t = (apx * abx + apy * aby + apz * abz) * inv_len2;
            if (t < 0.0f) t = 0.0f;
            if (t > 1.0f) t = 1.0f;
            float dx = apx - t * abx;
            float dy = apy - t * aby;
            float dz = apz - t * abz;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < cap_min_d2) cap_min_d2 = d2;
        }

        if (cap_min_d2 < FLT_MAX) {
            float dist = sqrtf(cap_min_d2) - c_r;
            if (dist < best_dist) {
                best_dist = dist;
                worst_cap = (uint32_t)c;
            }
        }
    }

    if (out_worst_capsule != NULL) {
        *out_worst_capsule = worst_cap;
    }
    return best_dist;
}

/*
 * Fast vectorized count + centroid of 3D points (SoA) falling inside an oriented bounding box.
 * Used at 60–200 Hz by System 2 for instant human-disturbance change detection.
 */
uint32_t fulcrum_count_points_in_obb_f32(
    const float* pts_x,
    const float* pts_y,
    const float* pts_z,
    size_t n_pts,
    const float center[3],
    const float rot_rows[9],
    const float half_extents[3],
    float out_centroid[3]
) {
    const float cx = center[0], cy = center[1], cz = center[2];
    const float r00 = rot_rows[0], r01 = rot_rows[1], r02 = rot_rows[2];
    const float r10 = rot_rows[3], r11 = rot_rows[4], r12 = rot_rows[5];
    const float r20 = rot_rows[6], r21 = rot_rows[7], r22 = rot_rows[8];
    const float hx = half_extents[0], hy = half_extents[1], hz = half_extents[2];

    uint32_t count = 0;
    float sum_x = 0.0f, sum_y = 0.0f, sum_z = 0.0f;

    size_t i = 0;
#if FULCRUM_HAS_NEON
    const float32x4_t v_cx = vdupq_n_f32(cx);
    const float32x4_t v_cy = vdupq_n_f32(cy);
    const float32x4_t v_cz = vdupq_n_f32(cz);
    const float32x4_t v_hx = vdupq_n_f32(hx);
    const float32x4_t v_hy = vdupq_n_f32(hy);
    const float32x4_t v_hz = vdupq_n_f32(hz);
    const float32x4_t v_r00 = vdupq_n_f32(r00), v_r01 = vdupq_n_f32(r01), v_r02 = vdupq_n_f32(r02);
    const float32x4_t v_r10 = vdupq_n_f32(r10), v_r11 = vdupq_n_f32(r11), v_r12 = vdupq_n_f32(r12);
    const float32x4_t v_r20 = vdupq_n_f32(r20), v_r21 = vdupq_n_f32(r21), v_r22 = vdupq_n_f32(r22);

    for (; i + 4 <= n_pts; i += 4) {
        float32x4_t px = vld1q_f32(pts_x + i);
        float32x4_t py = vld1q_f32(pts_y + i);
        float32x4_t pz = vld1q_f32(pts_z + i);
        float32x4_t dx = vsubq_f32(px, v_cx);
        float32x4_t dy = vsubq_f32(py, v_cy);
        float32x4_t dz = vsubq_f32(pz, v_cz);

        float32x4_t lx = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, v_r00), dy, v_r01), dz, v_r02);
        float32x4_t ly = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, v_r10), dy, v_r11), dz, v_r12);
        float32x4_t lz = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, v_r20), dy, v_r21), dz, v_r22);

        uint32x4_t m = vandq_u32(
            vandq_u32(vcleq_f32(vabsq_f32(lx), v_hx), vcleq_f32(vabsq_f32(ly), v_hy)),
            vcleq_f32(vabsq_f32(lz), v_hz)
        );
        uint32_t mask_lanes[4];
        vst1q_u32(mask_lanes, m);
        for (int k = 0; k < 4; ++k) {
            if (mask_lanes[k]) {
                count += 1;
                sum_x += pts_x[i + k];
                sum_y += pts_y[i + k];
                sum_z += pts_z[i + k];
            }
        }
    }
#endif
    for (; i < n_pts; ++i) {
        float dx = pts_x[i] - cx;
        float dy = pts_y[i] - cy;
        float dz = pts_z[i] - cz;
        float lx = r00 * dx + r01 * dy + r02 * dz;
        float ly = r10 * dx + r11 * dy + r12 * dz;
        float lz = r20 * dx + r21 * dy + r22 * dz;
        if (fabsf(lx) <= hx && fabsf(ly) <= hy && fabsf(lz) <= hz) {
            count += 1;
            sum_x += pts_x[i];
            sum_y += pts_y[i];
            sum_z += pts_z[i];
        }
    }

    if (out_centroid != NULL) {
        if (count > 0) {
            float inv = 1.0f / (float)count;
            out_centroid[0] = sum_x * inv;
            out_centroid[1] = sum_y * inv;
            out_centroid[2] = sum_z * inv;
        } else {
            out_centroid[0] = cx;
            out_centroid[1] = cy;
            out_centroid[2] = cz;
        }
    }
    return count;
}

int fulcrum_simd_has_neon(void) {
    return FULCRUM_HAS_NEON;
}

float fulcrum_point_capsule_dist_f32(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz,
    float r
) {
    return scalar_point_capsule_dist(px, py, pz, ax, ay, az, bx, by, bz, r);
}

/*
 * Real RGB-D Perception kernel (Robota-RSI Eq. 7-8 at native C11/NEON speed):
 * Unprojects a calibrated metric depth image `depth_m[height * width]` into world 3D points
 * X_c(u) = R_c * p_cam(u) + t_c, applies optional 2D mask `mask_u8`, crops to workspace bounds,
 * and subtracts all live robot arm/wrist/palm/finger capsules (geometric M_robot masking).
 *
 * `z_sign`: -1.0f for MuJoCo/OpenGL cameras (looking along -Z, +Y up),
 *           +1.0f for OpenCV/RealSense/LIBERO cameras (looking along +Z, +Y down).
 */
size_t fulcrum_unproject_depth_mask_robot_f32(
    const float* depth_m,
    const uint8_t* mask_u8,
    int width,
    int height,
    int stride_px,
    float fx,
    float fy,
    float cx,
    float cy,
    float z_sign,
    const float cam_rot[9],
    const float cam_pos[3],
    const float ws_min[3],
    const float ws_max[3],
    const float* cap_ax,
    const float* cap_ay,
    const float* cap_az,
    const float* cap_bx,
    const float* cap_by,
    const float* cap_bz,
    const float* cap_rad,
    size_t n_caps,
    float robot_pad_m,
    float* out_x,
    float* out_y,
    float* out_z,
    size_t max_out
) {
    if (!depth_m || width <= 0 || height <= 0 || fx <= 1e-6f || fy <= 1e-6f || max_out == 0) {
        return 0;
    }
    const int step = (stride_px > 0) ? stride_px : 1;
    const float inv_fx = 1.0f / fx;
    const float inv_fy = 1.0f / fy;
    const float y_sign = (z_sign < 0.0f) ? -1.0f : 1.0f;

    const float r00 = cam_rot[0], r01 = cam_rot[1], r02 = cam_rot[2];
    const float r10 = cam_rot[3], r11 = cam_rot[4], r12 = cam_rot[5];
    const float r20 = cam_rot[6], r21 = cam_rot[7], r22 = cam_rot[8];
    const float tx = cam_pos[0], ty = cam_pos[1], tz = cam_pos[2];

    size_t written = 0;
    for (int v = 0; v < height; v += step) {
        const float yc_unit = y_sign * ((float)v - cy) * inv_fy;
        const size_t row_off = (size_t)v * (size_t)width;
        for (int u = 0; u < width; u += step) {
            const size_t idx = row_off + (size_t)u;
            if (mask_u8 != NULL && mask_u8[idx] == 0) {
                continue;
            }
            const float d = depth_m[idx];
            if (!(d > 0.04f && d < 3.5f)) {
                continue;
            }
            const float xc = ((float)u - cx) * inv_fx * d;
            const float yc = yc_unit * d;
            const float zc = z_sign * d;

            const float wx = r00 * xc + r01 * yc + r02 * zc + tx;
            const float wy = r10 * xc + r11 * yc + r12 * zc + ty;
            const float wz = r20 * xc + r21 * yc + r22 * zc + tz;

            if (wx < ws_min[0] || wx > ws_max[0] ||
                wy < ws_min[1] || wy > ws_max[1] ||
                wz < ws_min[2] || wz > ws_max[2]) {
                continue;
            }

            // Geometric robot-body mask subtraction (M_robot): skip points inside any live arm capsule.
            int on_robot = 0;
            for (size_t c = 0; c < n_caps; ++c) {
                const float sd = scalar_point_capsule_dist(
                    wx, wy, wz,
                    cap_ax[c], cap_ay[c], cap_az[c],
                    cap_bx[c], cap_by[c], cap_bz[c],
                    cap_rad[c] + robot_pad_m
                );
                if (sd <= 0.0f) {
                    on_robot = 1;
                    break;
                }
            }
            if (on_robot) {
                continue;
            }

            out_x[written] = wx;
            out_y[written] = wy;
            out_z[written] = wz;
            written++;
            if (written >= max_out) {
                return written;
            }
        }
    }
    return written;
}
