#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct R2SVecPool R2SVecPool;

typedef struct {
    int32_t num_envs;
    int32_t nq;
    int32_t nv;
    int32_t nu;
    int32_t nbody;
    int32_t njnt;
    double dt;
} R2SVecMeta;

/// Create a thread-pooled vectorized MuJoCo environment of `num_envs` independent worlds from XML.
/// Returns NULL on error and populates `err_buf`.
R2SVecPool* r2s_vec_create(
    const char* xml,
    int32_t num_envs,
    int32_t num_threads,
    char* err_buf,
    int32_t err_cap
);

void r2s_vec_destroy(R2SVecPool* pool);

int32_t r2s_vec_meta(const R2SVecPool* pool, R2SVecMeta* out_meta);

/// Resolve a MuJoCo object index by type (`mjtObj` int) and name; returns -1 if missing.
int32_t r2s_vec_name2id(const R2SVecPool* pool, int32_t obj_type, const char* name);
/// Resolve the `qpos` starting index for a named joint, or -1 if missing.
int32_t r2s_vec_joint_qpos_adr(const R2SVecPool* pool, const char* joint_name);
/// Resolve a body or geom id by name, or -1 if missing.
int32_t r2s_vec_body_id(const R2SVecPool* pool, const char* body_name);
int32_t r2s_vec_geom_id(const R2SVecPool* pool, const char* geom_name);

/// Reset environment `env_idx` (or all envs when `env_idx < 0`). Returns 0 on success.
int32_t r2s_vec_reset(R2SVecPool* pool, int32_t env_idx);

/// Update per-environment mass, primary sliding friction, and joint damping in-place via `mj_setConst`.
/// Only valid on body_id in [1, nbody) and geom_id in [0, ngeom). Returns 0 on success.
int32_t r2s_vec_set_body_mass(R2SVecPool* pool, int32_t env_idx, int32_t body_id, double mass);
int32_t r2s_vec_set_geom_friction(R2SVecPool* pool, int32_t env_idx, int32_t geom_id, double slide_friction);
int32_t r2s_vec_set_body_friction(R2SVecPool* pool, int32_t env_idx, int32_t body_id, double slide_friction);
int32_t r2s_vec_set_joint_damping(R2SVecPool* pool, int32_t env_idx, const char* joint_name, double damping);
int32_t r2s_vec_set_body_pose(
    R2SVecPool* pool,
    int32_t env_idx,
    int32_t qpos_adr,
    const double xyz[3],
    const double quat_wxyz[4]
);

/// Apply `actions` (`num_envs * nu` floats, zero-copy) and advance all environments by `substeps` physics ticks
/// concurrently across worker threads. Writes `out_max_contact_force` (`num_envs`) and `out_nan_flags` (`num_envs`).
int32_t r2s_vec_step(
    R2SVecPool* pool,
    const double* actions,
    int32_t substeps,
    double* out_max_contact_force,
    uint8_t* out_nan_flags
);

/// Copy batched state into caller-owned contiguous arrays. Any nullable pointer is skipped.
int32_t r2s_vec_read_state(
    const R2SVecPool* pool,
    double* out_qpos,      // num_envs * nq
    double* out_qvel,      // num_envs * nv
    double* out_body_xpos, // num_envs * nbody * 3
    double* out_body_xquat // num_envs * nbody * 4
);

#ifdef __cplusplus
}
#endif
