#include "vec_mujoco.hpp"

#include <mujoco/mujoco.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

void write_err(char* err_buf, int32_t err_cap, const char* msg) {
    if (!err_buf || err_cap <= 0 || !msg) return;
    std::snprintf(err_buf, static_cast<size_t>(err_cap), "%s", msg);
}

struct EnvInstance {
    mjModel* model = nullptr;
    mjData* data = nullptr;
    double max_contact_force = 0.0;
    uint8_t has_nan = 0;

    ~EnvInstance() {
        if (data) mj_deleteData(data);
        if (model) mj_deleteModel(model);
    }
    EnvInstance() = default;
    EnvInstance(const EnvInstance&) = delete;
    EnvInstance& operator=(const EnvInstance&) = delete;
    EnvInstance(EnvInstance&& other) noexcept
        : model(other.model), data(other.data),
          max_contact_force(other.max_contact_force), has_nan(other.has_nan) {
        other.model = nullptr;
        other.data = nullptr;
    }
};

void step_one_env(EnvInstance& env, const double* act, int32_t substeps) {
    mjModel* m = env.model;
    mjData* d = env.data;
    if (m->nu > 0 && act != nullptr) {
        std::memcpy(d->ctrl, act, static_cast<size_t>(m->nu) * sizeof(double));
    }
    double max_f = 0.0;
    uint8_t bad = 0;
    for (int32_t s = 0; s < substeps; ++s) {
        mj_step(m, d);
        for (int i = 0; i < d->ncon; ++i) {
            mjtNum f[6] = {0};
            mj_contactForce(m, d, i, f);
            const double mag = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
            if (mag > max_f) max_f = mag;
        }
    }
    for (int i = 0; i < m->nq; ++i) {
        if (!std::isfinite(d->qpos[i])) { bad = 1; break; }
    }
    if (!bad) {
        for (int i = 0; i < m->nv; ++i) {
            if (!std::isfinite(d->qvel[i])) { bad = 1; break; }
        }
    }
    env.max_contact_force = max_f;
    env.has_nan = bad;
}

}  // namespace

struct R2SVecPool {
    std::vector<EnvInstance> envs;
    int32_t nq = 0;
    int32_t nv = 0;
    int32_t nu = 0;
    int32_t nbody = 0;
    int32_t njnt = 0;
    double dt = 0.0;

    // Reusable C++17 worker pool for lockstep parallel simulation steps.
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stopping = false;
    uint64_t epoch = 0;
    int32_t active_workers = 0;
    const double* pending_actions = nullptr;
    int32_t pending_substeps = 0;

    void start_threads(int32_t num_threads) {
        const int32_t n_workers = std::max<int32_t>(1, std::min<int32_t>(num_threads, static_cast<int32_t>(envs.size())));
        if (n_workers <= 1) return;
        for (int32_t tid = 0; tid < n_workers; ++tid) {
            workers.emplace_back([this, tid, n_workers]() {
                uint64_t seen_epoch = 0;
                for (;;) {
                    const double* acts = nullptr;
                    int32_t substeps = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stopping || epoch > seen_epoch; });
                        if (stopping) return;
                        seen_epoch = epoch;
                        acts = pending_actions;
                        substeps = pending_substeps;
                    }
                    const int32_t total = static_cast<int32_t>(envs.size());
                    for (int32_t idx = tid; idx < total; idx += n_workers) {
                        const double* a_ptr = (acts && nu > 0) ? (acts + static_cast<size_t>(idx) * nu) : nullptr;
                        step_one_env(envs[idx], a_ptr, substeps);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        active_workers -= 1;
                        if (active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~R2SVecPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
            cv_work.notify_all();
        }
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }
};

extern "C" {

R2SVecPool* r2s_vec_create(
    const char* xml,
    int32_t num_envs,
    int32_t num_threads,
    char* err_buf,
    int32_t err_cap
) {
    if (!xml || num_envs <= 0) {
        write_err(err_buf, err_cap, "Invalid xml or num_envs <= 0");
        return nullptr;
    }
    char parse_err[1024] = {0};
    mjSpec* spec = mj_parseXMLString(xml, nullptr, parse_err, sizeof(parse_err));
    if (!spec) {
        write_err(err_buf, err_cap, parse_err[0] ? parse_err : "mj_parseXMLString failed");
        return nullptr;
    }

    auto pool = std::make_unique<R2SVecPool>();
    pool->envs.reserve(static_cast<size_t>(num_envs));
    for (int32_t i = 0; i < num_envs; ++i) {
        mjModel* m = mj_compile(spec, nullptr);
        if (!m) {
            const char* se = mjs_getError(spec);
            write_err(err_buf, err_cap, (se && se[0]) ? se : "mj_compile failed");
            mj_deleteSpec(spec);
            return nullptr;
        }
        mjData* d = mj_makeData(m);
        if (!d) {
            mj_deleteModel(m);
            mj_deleteSpec(spec);
            write_err(err_buf, err_cap, "mj_makeData failed");
            return nullptr;
        }
        mj_forward(m, d);
        EnvInstance inst;
        inst.model = m;
        inst.data = d;
        pool->envs.push_back(std::move(inst));
    }
    mj_deleteSpec(spec);

    const mjModel* m0 = pool->envs[0].model;
    pool->nq = m0->nq;
    pool->nv = m0->nv;
    pool->nu = m0->nu;
    pool->nbody = m0->nbody;
    pool->njnt = m0->njnt;
    pool->dt = m0->opt.timestep;

    const int32_t hw = static_cast<int32_t>(std::max(1u, std::thread::hardware_concurrency()));
    const int32_t threads = (num_threads > 0) ? num_threads : hw;
    pool->start_threads(threads);
    return pool.release();
}

void r2s_vec_destroy(R2SVecPool* pool) {
    delete pool;
}

int32_t r2s_vec_meta(const R2SVecPool* pool, R2SVecMeta* out_meta) {
    if (!pool || !out_meta || pool->envs.empty()) return -1;
    out_meta->num_envs = static_cast<int32_t>(pool->envs.size());
    out_meta->nq = pool->nq;
    out_meta->nv = pool->nv;
    out_meta->nu = pool->nu;
    out_meta->nbody = pool->nbody;
    out_meta->njnt = pool->njnt;
    out_meta->dt = pool->dt;
    return 0;
}

int32_t r2s_vec_name2id(const R2SVecPool* pool, int32_t obj_type, const char* name) {
    if (!pool || !name || pool->envs.empty()) return -1;
    return mj_name2id(pool->envs[0].model, obj_type, name);
}

int32_t r2s_vec_joint_qpos_adr(const R2SVecPool* pool, const char* joint_name) {
    if (!pool || !joint_name || pool->envs.empty()) return -1;
    const mjModel* m = pool->envs[0].model;
    const int jid = mj_name2id(m, mjOBJ_JOINT, joint_name);
    if (jid < 0 || jid >= m->njnt) return -1;
    return m->jnt_qposadr[jid];
}

int32_t r2s_vec_body_id(const R2SVecPool* pool, const char* body_name) {
    if (!pool || !body_name || pool->envs.empty()) return -1;
    return mj_name2id(pool->envs[0].model, mjOBJ_BODY, body_name);
}

int32_t r2s_vec_geom_id(const R2SVecPool* pool, const char* geom_name) {
    if (!pool || !geom_name || pool->envs.empty()) return -1;
    return mj_name2id(pool->envs[0].model, mjOBJ_GEOM, geom_name);
}

int32_t r2s_vec_reset(R2SVecPool* pool, int32_t env_idx) {
    if (!pool || pool->envs.empty()) return -1;
    if (env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    if (env_idx < 0) {
        for (auto& e : pool->envs) {
            mj_resetData(e.model, e.data);
            mj_forward(e.model, e.data);
            e.max_contact_force = 0.0;
            e.has_nan = 0;
        }
        return 0;
    }
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    mj_resetData(e.model, e.data);
    mj_forward(e.model, e.data);
    e.max_contact_force = 0.0;
    e.has_nan = 0;
    return 0;
}

int32_t r2s_vec_set_body_mass(R2SVecPool* pool, int32_t env_idx, int32_t body_id, double mass) {
    if (!pool || env_idx < 0 || env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    if (mass <= 0.0 || !std::isfinite(mass)) return -1;
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    if (body_id <= 0 || body_id >= e.model->nbody) return -1;
    const double ratio = mass / std::max(1e-9, static_cast<double>(e.model->body_mass[body_id]));
    e.model->body_mass[body_id] = mass;
    for (int k = 0; k < 3; ++k) {
        e.model->body_inertia[body_id * 3 + k] *= ratio;
    }
    mj_setConst(e.model, e.data);
    mj_forward(e.model, e.data);
    return 0;
}

int32_t r2s_vec_set_geom_friction(R2SVecPool* pool, int32_t env_idx, int32_t geom_id, double slide_friction) {
    if (!pool || env_idx < 0 || env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    if (slide_friction <= 0.0 || !std::isfinite(slide_friction)) return -1;
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    if (geom_id < 0 || geom_id >= e.model->ngeom) return -1;
    e.model->geom_friction[geom_id * 3] = slide_friction;
    mj_forward(e.model, e.data);
    return 0;
}

int32_t r2s_vec_set_body_friction(R2SVecPool* pool, int32_t env_idx, int32_t body_id, double slide_friction) {
    if (!pool || env_idx < 0 || env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    if (slide_friction <= 0.0 || !std::isfinite(slide_friction)) return -1;
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    if (body_id < 0 || body_id >= e.model->nbody) return -1;
    int updated = 0;
    for (int g = 0; g < e.model->ngeom; ++g) {
        if (e.model->geom_bodyid[g] == body_id) {
            e.model->geom_friction[g * 3] = slide_friction;
            updated += 1;
        }
    }
    if (updated == 0) return -1;
    mj_forward(e.model, e.data);
    return 0;
}

int32_t r2s_vec_set_joint_damping(R2SVecPool* pool, int32_t env_idx, const char* joint_name, double damping) {
    if (!pool || !joint_name || env_idx < 0 || env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    if (damping < 0.0 || !std::isfinite(damping)) return -1;
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    const int jid = mj_name2id(e.model, mjOBJ_JOINT, joint_name);
    if (jid < 0 || jid >= e.model->njnt) return -1;
    const int dof_adr = e.model->jnt_dofadr[jid];
    if (dof_adr < 0 || dof_adr >= e.model->nv) return -1;
    e.model->dof_damping[dof_adr] = damping;
    mj_setConst(e.model, e.data);
    mj_forward(e.model, e.data);
    return 0;
}

int32_t r2s_vec_set_body_pose(
    R2SVecPool* pool,
    int32_t env_idx,
    int32_t qpos_adr,
    const double xyz[3],
    const double quat_wxyz[4]
) {
    if (!pool || !xyz || !quat_wxyz || env_idx < 0 || env_idx >= static_cast<int32_t>(pool->envs.size())) return -1;
    auto& e = pool->envs[static_cast<size_t>(env_idx)];
    if (qpos_adr < 0 || qpos_adr + 7 > e.model->nq) return -1;
    for (int k = 0; k < 3; ++k) e.data->qpos[qpos_adr + k] = xyz[k];
    for (int k = 0; k < 4; ++k) e.data->qpos[qpos_adr + 3 + k] = quat_wxyz[k];
    mj_forward(e.model, e.data);
    return 0;
}

int32_t r2s_vec_step(
    R2SVecPool* pool,
    const double* actions,
    int32_t substeps,
    double* out_max_contact_force,
    uint8_t* out_nan_flags
) {
    if (!pool || pool->envs.empty() || substeps <= 0) return -1;
    if (pool->workers.empty()) {
        for (size_t i = 0; i < pool->envs.size(); ++i) {
            const double* a_ptr = (actions && pool->nu > 0) ? (actions + i * pool->nu) : nullptr;
            step_one_env(pool->envs[i], a_ptr, substeps);
        }
    } else {
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            pool->pending_actions = actions;
            pool->pending_substeps = substeps;
            pool->active_workers = static_cast<int32_t>(pool->workers.size());
            pool->epoch += 1;
        }
        pool->cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(pool->mu);
            pool->cv_done.wait(lk, [&]() { return pool->active_workers == 0; });
        }
    }
    for (size_t i = 0; i < pool->envs.size(); ++i) {
        if (out_max_contact_force) out_max_contact_force[i] = pool->envs[i].max_contact_force;
        if (out_nan_flags) out_nan_flags[i] = pool->envs[i].has_nan;
    }
    return 0;
}

int32_t r2s_vec_read_state(
    const R2SVecPool* pool,
    double* out_qpos,
    double* out_qvel,
    double* out_body_xpos,
    double* out_body_xquat
) {
    if (!pool || pool->envs.empty()) return -1;
    const size_t nq = static_cast<size_t>(pool->nq);
    const size_t nv = static_cast<size_t>(pool->nv);
    const size_t nb3 = static_cast<size_t>(pool->nbody) * 3;
    const size_t nb4 = static_cast<size_t>(pool->nbody) * 4;
    for (size_t i = 0; i < pool->envs.size(); ++i) {
        const mjData* d = pool->envs[i].data;
        if (out_qpos && nq > 0) std::memcpy(out_qpos + i * nq, d->qpos, nq * sizeof(double));
        if (out_qvel && nv > 0) std::memcpy(out_qvel + i * nv, d->qvel, nv * sizeof(double));
        if (out_body_xpos && nb3 > 0) std::memcpy(out_body_xpos + i * nb3, d->xpos, nb3 * sizeof(double));
        if (out_body_xquat && nb4 > 0) std::memcpy(out_body_xquat + i * nb4, d->xquat, nb4 * sizeof(double));
    }
    return 0;
}

}  // extern "C"
