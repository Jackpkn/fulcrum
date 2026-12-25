/*
 * Direct C11 MuJoCo C-API bridge for Fulcrum (zero Python on the 1 kHz control loop).
 *
 * Key properties:
 *   1. DOF-generic (1..=8 DoF): auto-discovers the arm kinematic chain, actuators, and
 *      live moving gripper fingers directly from mjModel by walking up/down from `ee_site`.
 *   2. Exact multi-geom self-geometry: extracts every link's physical collision geoms
 *      (real STL/OBJ meshes via vertex AABB, boxes, cylinders, capsules, plus live fingers)
 *      and auto-computes wrist_length_m, palm_half_width_m, finger_length_m, tip_overhang_m.
 *   3. Ultra-fast zero-reset hot paths: skips mj_resetData, mesh collision, and constraint
 *      solvers during FK/CCD and 1 kHz M(q)/h(q,qdot) dynamics (~5-25 us per call).
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define MAX_ARM_DOF 8
#define MAX_CHAIN_BODIES 16
#define MAX_COLLISION_CAPSULES 32
#define MAX_FINGERS 2

typedef struct {
    int body_id;
    uint16_t body_group;
    uint8_t is_finger;
    uint8_t _pad;
    float radius_m;
    float p0_local[3];
    float p1_local[3];
    char name[20];
} LocalCapsule;

typedef struct {
    mjModel* m;
    mjData* d;
    mjData* dyn_d;
    int ee_site_id;
    int ee_body_id;
    int dof;
    int jnt_id[MAX_ARM_DOF];
    int qpos_adr[MAX_ARM_DOF];
    int dof_adr[MAX_ARM_DOF];
    int act_id[MAX_ARM_DOF];
    int n_fingers;
    int finger_body_id[MAX_FINGERS];
    int finger_jnt_id[MAX_FINGERS];
    int finger_qpos[MAX_FINGERS];
    int grip_act_id;
    double grip_act_is_tendon;
    int n_chain_bodies;
    int chain_body_id[MAX_CHAIN_BODIES];
    int n_capsules;
    LocalCapsule capsules[MAX_COLLISION_CAPSULES];
    double* jacp_buf;
    double* jacr_buf;
    double* full_m_buf;
} FulcrumMj;

typedef struct {
    double timestamp_s;
    int32_t dof;
    int32_t _pad;
    double q[MAX_ARM_DOF];
    double qdot[MAX_ARM_DOF];
    double jaw_width_m;
} FulcrumMjState;

typedef struct {
    float ax, ay, az;
    float bx, by, bz;
    float rad;
    uint16_t group;
    uint8_t is_finger;
    uint8_t _pad;
} FulcrumMjWorldCapsule;

typedef struct {
    double ee_pos[3];
    double ee_mat[9];
    int32_t dof;
    int32_t n_capsules;
    int32_t n_repulse_links;
    int32_t _pad;
    double jp[3 * MAX_ARM_DOF];
    double jr[3 * MAX_ARM_DOF];
    FulcrumMjWorldCapsule capsules[MAX_COLLISION_CAPSULES];
    int32_t repulse_link_idx[MAX_CHAIN_BODIES];
    double repulse_pos[MAX_CHAIN_BODIES * 3];
    double repulse_jacp[MAX_CHAIN_BODIES * 3 * MAX_ARM_DOF];
} FulcrumMjFk;

typedef struct {
    int32_t body_index;
    uint16_t body_group;
    uint8_t is_finger;
    uint8_t _pad;
    float radius_m;
    float p0_local[3];
    float p1_local[3];
    char name[20];
} FulcrumMjCapsuleMeta;

typedef struct {
    int32_t dof;
    int32_t n_capsules;
    double dt;
    double q_min[MAX_ARM_DOF];
    double q_max[MAX_ARM_DOF];
    double torque_limit[MAX_ARM_DOF];
    double gripper_min_width_m;
    double gripper_max_width_m;
    double gripper_finger_length_m;
    double gripper_tip_overhang_m;
    double gripper_finger_half_thick_m;
    double gripper_palm_radius_m;
    double wrist_length_m;
    double palm_half_width_m;
    double base_pos[3];
    double max_reach_m;
    FulcrumMjCapsuleMeta capsules[MAX_COLLISION_CAPSULES];
    /* Configuration-invariant per-joint sweep radii (see compute_joint_sweep_radii). */
    double joint_sweep_radius_m[MAX_ARM_DOF];
    double joint_ee_radius_m[MAX_ARM_DOF];
} FulcrumMjLimits;

typedef struct {
    float center[3];
    float half_extents[3];
    float quat[4];
    char name[32];
} FulcrumMjSceneBody;

static void quat_rotate_vec3(const double q[4], const double v[3], double out[3]) {
    double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    double tx = 2.0 * (qy * v[2] - qz * v[1]);
    double ty = 2.0 * (qz * v[0] - qx * v[2]);
    double tz = 2.0 * (qx * v[1] - qy * v[0]);
    out[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    out[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    out[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

static void mat3_mul_vec3_f32(const double m[9], const double pos[3], const float v[3], float out[3]) {
    out[0] = (float)(pos[0] + m[0] * v[0] + m[1] * v[1] + m[2] * v[2]);
    out[1] = (float)(pos[1] + m[3] * v[0] + m[4] * v[1] + m[5] * v[2]);
    out[2] = (float)(pos[2] + m[6] * v[0] + m[7] * v[1] + m[8] * v[2]);
}

/* Convert a MuJoCo box or mesh local AABB into a tight local capsule along its longest axis. */
static void aabb_to_local_capsule(
    const double center_g[3],
    const double half_g[3],
    const double geom_pos[3],
    const double geom_quat[4],
    float out_p0[3],
    float out_p1[3],
    float* out_r
) {
    double s[3] = {half_g[0], half_g[1], half_g[2]};
    int max_axis = 0;
    if (s[1] > s[max_axis]) max_axis = 1;
    if (s[2] > s[max_axis]) max_axis = 2;

    double r = 0.0;
    for (int a = 0; a < 3; ++a) {
        if (a != max_axis && s[a] > r) r = s[a];
    }
    if (r < 0.004) r = 0.004;
    double half_seg = s[max_axis] - r;
    if (half_seg < 0.0) half_seg = 0.0;

    double lp0[3] = {center_g[0], center_g[1], center_g[2]};
    double lp1[3] = {center_g[0], center_g[1], center_g[2]};
    lp0[max_axis] -= half_seg;
    lp1[max_axis] += half_seg;

    double rp0[3], rp1[3];
    quat_rotate_vec3(geom_quat, lp0, rp0);
    quat_rotate_vec3(geom_quat, lp1, rp1);
    for (int a = 0; a < 3; ++a) {
        out_p0[a] = (float)(geom_pos[a] + rp0[a]);
        out_p1[a] = (float)(geom_pos[a] + rp1[a]);
    }
    *out_r = (float)r;
}

static void extract_body_capsules(FulcrumMj* ctx, int body_id, uint16_t group, uint8_t is_finger) {
    const mjModel* m = ctx->m;
    const char* bname = mj_id2name(m, mjOBJ_BODY, body_id);
    if (!bname) bname = "link";

    int gstart = m->body_geomadr[body_id];
    int gnum = m->body_geomnum[body_id];
    if (gstart < 0 || gnum <= 0) return;

    // Prefer physical collision geoms (group != 2 or contype != 0); fallback to any non-plane geom.
    int has_collision_geom = 0;
    for (int g = gstart; g < gstart + gnum; ++g) {
        if (m->geom_type[g] == mjGEOM_PLANE) continue;
        if (m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0 || m->geom_group[g] == 3) {
            has_collision_geom = 1;
            break;
        }
    }

    for (int g = gstart; g < gstart + gnum && ctx->n_capsules < MAX_COLLISION_CAPSULES; ++g) {
        int gtype = m->geom_type[g];
        if (gtype == mjGEOM_PLANE) continue;
        if (has_collision_geom) {
            int is_col = (m->geom_contype[g] != 0 || m->geom_conaffinity[g] != 0 || m->geom_group[g] == 3);
            if (!is_col) continue;
        }

        const double* gpos = m->geom_pos + 3 * g;
        const double* gquat = m->geom_quat + 4 * g;
        const double* gsize = m->geom_size + 3 * g;

        LocalCapsule cap;
        memset(&cap, 0, sizeof(cap));
        cap.body_id = body_id;
        cap.body_group = group;
        cap.is_finger = is_finger;
        const char* gname = mj_id2name(m, mjOBJ_GEOM, g);
        const char* label = (gname && gname[0]) ? gname : bname;
        strncpy(cap.name, label, sizeof(cap.name) - 1);

        if (gtype == mjGEOM_CAPSULE || gtype == mjGEOM_CYLINDER) {
            double r = gsize[0];
            double h = gsize[1];
            double lp0[3] = {0.0, 0.0, -h};
            double lp1[3] = {0.0, 0.0, +h};
            double rp0[3], rp1[3];
            quat_rotate_vec3(gquat, lp0, rp0);
            quat_rotate_vec3(gquat, lp1, rp1);
            for (int a = 0; a < 3; ++a) {
                cap.p0_local[a] = (float)(gpos[a] + rp0[a]);
                cap.p1_local[a] = (float)(gpos[a] + rp1[a]);
            }
            cap.radius_m = (float)r;
        } else if (gtype == mjGEOM_SPHERE) {
            for (int a = 0; a < 3; ++a) {
                cap.p0_local[a] = (float)gpos[a];
                cap.p1_local[a] = (float)gpos[a];
            }
            cap.radius_m = (float)gsize[0];
        } else if (gtype == mjGEOM_BOX) {
            double zero[3] = {0.0, 0.0, 0.0};
            aabb_to_local_capsule(zero, gsize, gpos, gquat, cap.p0_local, cap.p1_local, &cap.radius_m);
        } else if (gtype == mjGEOM_MESH) {
            int mid = m->geom_dataid[g];
            if (mid < 0 || mid >= m->nmesh) continue;
            int vadr = m->mesh_vertadr[mid];
            int vnum = m->mesh_vertnum[mid];
            if (vnum <= 0) continue;
            double bmin[3] = {1e9, 1e9, 1e9};
            double bmax[3] = {-1e9, -1e9, -1e9};
            for (int v = 0; v < vnum; ++v) {
                const float* vp = m->mesh_vert + 3 * (vadr + v);
                for (int a = 0; a < 3; ++a) {
                    if (vp[a] < bmin[a]) bmin[a] = vp[a];
                    if (vp[a] > bmax[a]) bmax[a] = vp[a];
                }
            }
            double center[3], half[3];
            for (int a = 0; a < 3; ++a) {
                center[a] = 0.5 * (bmin[a] + bmax[a]);
                half[a] = 0.5 * (bmax[a] - bmin[a]);
            }
            aabb_to_local_capsule(center, half, gpos, gquat, cap.p0_local, cap.p1_local, &cap.radius_m);
        } else {
            continue;
        }
        ctx->capsules[ctx->n_capsules++] = cap;
    }
}

static int find_joint_actuator(const mjModel* m, int jnt_id) {
    for (int a = 0; a < m->nu; ++a) {
        if (m->actuator_trntype[a] == mjTRN_JOINT && m->actuator_trnid[2 * a] == jnt_id) {
            return a;
        }
    }
    return -1;
}

static int find_gripper_actuator(const mjModel* m, const int* finger_jnts, int n_fingers) {
    // Prefer tendon actuator (e.g. Panda `split` / `grip_split`) if present.
    for (int a = 0; a < m->nu; ++a) {
        if (m->actuator_trntype[a] == mjTRN_TENDON) {
            return a;
        }
    }
    if (n_fingers > 0) {
        return find_joint_actuator(m, finger_jnts[0]);
    }
    return -1;
}

static FulcrumMj* fulcrum_mj_init_model(mjModel* m, const char* ee_site_name, char* err_buf, int err_len) {
    int site_id = mj_name2id(m, mjOBJ_SITE, ee_site_name ? ee_site_name : "ee_tip");
    if (site_id < 0) {
        snprintf(err_buf, (size_t)err_len, "ee_site '%s' not found in MuJoCo model", ee_site_name ? ee_site_name : "ee_tip");
        mj_deleteModel(m);
        return NULL;
    }

    FulcrumMj* ctx = (FulcrumMj*)calloc(1, sizeof(FulcrumMj));
    ctx->m = m;
    ctx->d = mj_makeData(m);
    ctx->dyn_d = mj_makeData(m);
    ctx->ee_site_id = site_id;
    ctx->ee_body_id = m->site_bodyid[site_id];
    ctx->grip_act_id = -1;

    // 1. Walk UP from ee_body_id to worldbody (0) to discover exact kinematic chain.
    int rev[MAX_CHAIN_BODIES];
    int n_rev = 0;
    int cur = ctx->ee_body_id;
    while (cur > 0 && n_rev < MAX_CHAIN_BODIES) {
        rev[n_rev++] = cur;
        cur = m->body_parentid[cur];
    }
    for (int i = 0; i < n_rev; ++i) {
        ctx->chain_body_id[i] = rev[n_rev - 1 - i];
    }
    ctx->n_chain_bodies = n_rev;

    // 2. Discover arm hinge joints (any DOF 1..=8) and their actuators along the chain. The arm is the run
    //    of limited hinges after the last platform joint: a mobile base / torso (prismatic joints or an
    //    unlimited yaw hinge) carries the arm but is not part of it, so meeting one restarts the run.
    for (int i = 0; i < ctx->n_chain_bodies; ++i) {
        int bid = ctx->chain_body_id[i];
        int jstart = m->body_jntadr[bid];
        int jnum = m->body_jntnum[bid];
        for (int j = jstart; j < jstart + jnum; ++j) {
            int platform = m->jnt_type[j] != mjJNT_HINGE || !m->jnt_limited[j];
            if (platform) {
                ctx->dof = 0;
                continue;
            }
            if (ctx->dof < MAX_ARM_DOF) {
                int idx = ctx->dof++;
                ctx->jnt_id[idx] = j;
                ctx->qpos_adr[idx] = m->jnt_qposadr[j];
                ctx->dof_adr[idx] = m->jnt_dofadr[j];
                ctx->act_id[idx] = find_joint_actuator(m, j);
            }
        }
    }
    if (ctx->dof <= 0) {
        snprintf(err_buf, (size_t)err_len, "no arm hinge joints found on chain to ee_site");
        mj_deleteData(ctx->dyn_d);
        mj_deleteData(ctx->d);
        mj_deleteModel(m);
        free(ctx);
        return NULL;
    }

    // 3. Discover live sliding gripper fingers: slide-joint bodies hanging off the wrist, i.e. any chain
    //    body at or after the last arm hinge (the ee site may sit on a sibling of the fingers).
    int wrist_first = 0;
    for (int i = 0; i < ctx->n_chain_bodies; ++i) {
        if (m->body_parentid[m->jnt_bodyid[ctx->jnt_id[ctx->dof - 1]]] == ctx->chain_body_id[i] ||
            m->jnt_bodyid[ctx->jnt_id[ctx->dof - 1]] == ctx->chain_body_id[i]) {
            wrist_first = i;
        }
    }
    for (int b = 1; b < m->nbody && ctx->n_fingers < MAX_FINGERS; ++b) {
        int on_wrist = 0;
        for (int i = wrist_first; i < ctx->n_chain_bodies; ++i) {
            if (m->body_parentid[b] == ctx->chain_body_id[i]) on_wrist = 1;
        }
        if (!on_wrist) continue;
        int jstart = m->body_jntadr[b];
        int jnum = m->body_jntnum[b];
        for (int j = jstart; j < jstart + jnum; ++j) {
            if (m->jnt_type[j] == mjJNT_SLIDE) {
                int f = ctx->n_fingers++;
                ctx->finger_body_id[f] = b;
                ctx->finger_jnt_id[f] = j;
                ctx->finger_qpos[f] = m->jnt_qposadr[j];
                break;
            }
        }
    }
    ctx->grip_act_id = find_gripper_actuator(m, ctx->finger_jnt_id, ctx->n_fingers);

    // 4. Auto-extract exact multi-geom local collision capsules for EVERY chain link + live fingers!
    for (int i = 0; i < ctx->n_chain_bodies; ++i) {
        extract_body_capsules(ctx, ctx->chain_body_id[i], (uint16_t)i, 0);
    }
    for (int f = 0; f < ctx->n_fingers; ++f) {
        extract_body_capsules(ctx, ctx->finger_body_id[f], (uint16_t)ctx->n_chain_bodies, 1);
        // Rigid finger descendants (e.g. fingertip pads) move with the finger.
        for (int b = 1; b < m->nbody; ++b) {
            int anc = m->body_parentid[b];
            while (anc > 0 && anc != ctx->finger_body_id[f]) anc = m->body_parentid[anc];
            if (anc == ctx->finger_body_id[f] && m->body_jntnum[b] == 0) {
                extract_body_capsules(ctx, b, (uint16_t)ctx->n_chain_bodies, 1);
            }
        }
    }

    ctx->jacp_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    ctx->jacr_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    ctx->full_m_buf = (double*)calloc((size_t)(m->nv * m->nv), sizeof(double));
    mj_forward(ctx->m, ctx->d);
    mj_forward(ctx->m, ctx->dyn_d);
    return ctx;
}

FulcrumMj* fulcrum_mj_create_from_xml(const char* xml, const char* ee_site_name, char* err_buf, int err_len) {
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    mj_addBufferVFS(&vfs, "scene.xml", xml, (int)strlen(xml));
    mjModel* m = mj_loadXML("scene.xml", &vfs, err_buf, err_len);
    mj_deleteVFS(&vfs);
    if (!m) return NULL;
    return fulcrum_mj_init_model(m, ee_site_name, err_buf, err_len);
}

FulcrumMj* fulcrum_mj_create_from_path(const char* xml_path, const char* ee_site_name, char* err_buf, int err_len) {
    mjModel* m = mj_loadXML(xml_path, NULL, err_buf, err_len);
    if (!m) return NULL;
    return fulcrum_mj_init_model(m, ee_site_name, err_buf, err_len);
}

void fulcrum_mj_destroy(FulcrumMj* ctx) {
    if (!ctx) return;
    free(ctx->jacp_buf);
    free(ctx->jacr_buf);
    free(ctx->full_m_buf);
    if (ctx->dyn_d) mj_deleteData(ctx->dyn_d);
    if (ctx->d) mj_deleteData(ctx->d);
    if (ctx->m) mj_deleteModel(ctx->m);
    free(ctx);
}

static double max_finger_open_one(const FulcrumMj* ctx) {
    if (ctx->n_fingers <= 0) return 0.04;
    int jid = ctx->finger_jnt_id[0];
    double hi = ctx->m->jnt_range[2 * jid + 1];
    return hi > 1e-4 ? hi : 0.04;
}

static void apply_gripper_ctrl(FulcrumMj* ctx, double gripper_width_m) {
    if (ctx->grip_act_id < 0) return;
    double half_w = 0.5 * gripper_width_m;
    double max_one = max_finger_open_one(ctx);
    if (half_w < 0.0) half_w = 0.0;
    if (half_w > max_one) half_w = max_one;
    // Handle both standard 0..0.04 position actuators and Panda 0..255 general actuators!
    double cr_hi = ctx->m->actuator_ctrlrange[2 * ctx->grip_act_id + 1];
    if (cr_hi > 1.0) {
        ctx->d->ctrl[ctx->grip_act_id] = (half_w / max_one) * cr_hi;
    } else {
        ctx->d->ctrl[ctx->grip_act_id] = half_w;
    }
}

void fulcrum_mj_reset(FulcrumMj* ctx, const double* q_init, int n_q, int settle_steps) {
    mj_resetData(ctx->m, ctx->d);
    double max_one = max_finger_open_one(ctx);
    for (int i = 0; i < ctx->dof && i < n_q; ++i) {
        ctx->d->qpos[ctx->qpos_adr[i]] = q_init[i];
    }
    for (int f = 0; f < ctx->n_fingers; ++f) {
        ctx->d->qpos[ctx->finger_qpos[f]] = max_one;
    }
    mj_forward(ctx->m, ctx->d);

    for (int s = 0; s < settle_steps; ++s) {
        mj_forward(ctx->m, ctx->d);
        for (int i = 0; i < ctx->dof; ++i) {
            int dof = ctx->dof_adr[i];
            double qerr = (i < n_q ? q_init[i] : 0.0) - ctx->d->qpos[ctx->qpos_adr[i]];
            double tau = 60.0 * qerr - 12.0 * ctx->d->qvel[dof] + ctx->d->qfrc_bias[dof];
            if (ctx->act_id[i] >= 0) ctx->d->ctrl[ctx->act_id[i]] = tau;
        }
        apply_gripper_ctrl(ctx, 2.0 * max_one);
        mj_step(ctx->m, ctx->d);
    }
    mj_forward(ctx->m, ctx->d);
    // Sync dyn_d once so fast zero-reset FK/dynamics never sees stale finger or object state.
    memcpy(ctx->dyn_d->qpos, ctx->d->qpos, (size_t)ctx->m->nq * sizeof(double));
    memset(ctx->dyn_d->qvel, 0, (size_t)ctx->m->nv * sizeof(double));
    mj_kinematics(ctx->m, ctx->dyn_d);
}

static int body_is_ancestor_or_self(const mjModel* m, int anc, int b) {
    while (b > 0) {
        if (b == anc) return 1;
        b = m->body_parentid[b];
    }
    return anc == 0;
}

/* Deepest arm joint index whose motion moves body `b` (-1 if none). */
static int deepest_arm_joint_for_body(const FulcrumMj* ctx, int b) {
    int k = -1;
    for (int i = 0; i < ctx->dof; ++i) {
        int jb = ctx->m->jnt_bodyid[ctx->jnt_id[i]];
        if (body_is_ancestor_or_self(ctx->m, jb, b)) k = i;
    }
    return k;
}

static double dist3(const double* a, const double* b) {
    double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return sqrt(dx * dx + dy * dy + dz * dz);
}

/*
 * Configuration-invariant upper bound R_i on the distance between arm joint i's axis anchor and
 * any point of the robot's collision geometry it moves (and separately the ee site).
 *
 * For a point p rigidly attached after joint k (the deepest arm joint moving it), the triangle
 * inequality over the serial chain gives |p - a_i| <= sum_{t=i}^{k-1} |a_{t+1} - a_t| + |p - a_k|.
 * Every term is invariant under arm motion because consecutive anchors and p are rigidly fixed in
 * the respective link frames. Finger capsules are evaluated at both slide-joint range limits
 * (distance to a point moving on a line is convex, so the extremes bound every opening).
 * Any point's speed is then bounded by sum_i |qdot_i| * R_i, which makes swept checks sound.
 */
static void compute_joint_sweep_radii(const FulcrumMj* ctx, const mjData* d, double* radii, double* ee_radii) {
    const mjModel* m = ctx->m;
    double chain[MAX_ARM_DOF];
    chain[0] = 0.0;
    for (int i = 1; i < ctx->dof; ++i) {
        chain[i] = chain[i - 1] + dist3(d->xanchor + 3 * ctx->jnt_id[i], d->xanchor + 3 * ctx->jnt_id[i - 1]);
    }
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        radii[i] = 0.0;
        ee_radii[i] = 0.0;
    }

    for (int c = 0; c < ctx->n_capsules; ++c) {
        const LocalCapsule* lc = &ctx->capsules[c];
        int k = deepest_arm_joint_for_body(ctx, lc->body_id);
        if (k < 0) continue;
        const double* ak = d->xanchor + 3 * ctx->jnt_id[k];
        float w0f[3], w1f[3];
        mat3_mul_vec3_f32(d->xmat + 9 * lc->body_id, d->xpos + 3 * lc->body_id, lc->p0_local, w0f);
        mat3_mul_vec3_f32(d->xmat + 9 * lc->body_id, d->xpos + 3 * lc->body_id, lc->p1_local, w1f);
        double pts[4][3];
        int n_pts = 2;
        for (int a = 0; a < 3; ++a) {
            pts[0][a] = w0f[a];
            pts[1][a] = w1f[a];
        }
        if (lc->is_finger) {
            for (int f = 0; f < ctx->n_fingers; ++f) {
                if (ctx->finger_body_id[f] != lc->body_id) continue;
                int jid = ctx->finger_jnt_id[f];
                double cur = d->qpos[ctx->finger_qpos[f]];
                const double* ax = d->xaxis + 3 * jid;
                double lo = m->jnt_range[2 * jid] - cur;
                double hi = m->jnt_range[2 * jid + 1] - cur;
                n_pts = 4;
                for (int a = 0; a < 3; ++a) {
                    pts[2][a] = pts[0][a] + ax[a] * hi;
                    pts[3][a] = pts[1][a] + ax[a] * hi;
                    pts[0][a] += ax[a] * lo;
                    pts[1][a] += ax[a] * lo;
                }
            }
        }
        double local = 0.0;
        for (int p = 0; p < n_pts; ++p) {
            double dp = dist3(pts[p], ak) + lc->radius_m;
            if (dp > local) local = dp;
        }
        for (int i = 0; i <= k; ++i) {
            double r = chain[k] - chain[i] + local;
            if (r > radii[i]) radii[i] = r;
        }
    }

    int k_ee = deepest_arm_joint_for_body(ctx, ctx->ee_body_id);
    if (k_ee >= 0) {
        double local = dist3(d->site_xpos + 3 * ctx->ee_site_id, d->xanchor + 3 * ctx->jnt_id[k_ee]);
        for (int i = 0; i <= k_ee; ++i) {
            ee_radii[i] = chain[k_ee] - chain[i] + local;
            if (ee_radii[i] > radii[i]) radii[i] = ee_radii[i];
        }
    }
}

void fulcrum_mj_get_limits(const FulcrumMj* ctx, FulcrumMjLimits* out) {
    memset(out, 0, sizeof(*out));
    const mjModel* m = ctx->m;
    out->dof = ctx->dof;
    out->n_capsules = ctx->n_capsules;
    out->dt = m->opt.timestep;

    for (int i = 0; i < ctx->dof; ++i) {
        int jid = ctx->jnt_id[i];
        out->q_min[i] = m->jnt_range[2 * jid];
        out->q_max[i] = m->jnt_range[2 * jid + 1];
        int aid = ctx->act_id[i];
        if (aid >= 0) {
            double hi = fabs(m->actuator_ctrlrange[2 * aid + 1]);
            double lo = fabs(m->actuator_ctrlrange[2 * aid]);
            out->torque_limit[i] = (hi > lo ? hi : lo);
            if (out->torque_limit[i] <= 0.0) out->torque_limit[i] = 87.0;
        } else {
            out->torque_limit[i] = 87.0;
        }
    }

    // Auto-derive gripper opening range directly from finger slide joints.
    double jaw_max = 0.0;
    for (int f = 0; f < ctx->n_fingers; ++f) {
        int jid = ctx->finger_jnt_id[f];
        jaw_max += fmax(0.0, m->jnt_range[2 * jid + 1]);
    }
    out->gripper_min_width_m = 0.0;
    out->gripper_max_width_m = jaw_max > 1e-4 ? jaw_max : 0.08;

    // Auto-derive wrist_length_m, palm_half_width_m, finger_length_m, finger_tip_overhang_m from mjModel!
    const double* ee_pos = ctx->d->site_xpos + 3 * ctx->ee_site_id;
    const double* ee_mat = ctx->d->site_xmat + 9 * ctx->ee_site_id;
    // Approach axis (+Z of ee_site in world frame)
    double z_ee[3] = {ee_mat[2], ee_mat[5], ee_mat[8]};

    // Wrist length: exact kinematic distance from wrist joint body to ee_tip.
    int wrist_bid = (ctx->n_chain_bodies >= 2) ? ctx->chain_body_id[ctx->n_chain_bodies - 2] : ctx->ee_body_id;
    const double* wrist_pos = ctx->d->xpos + 3 * wrist_bid;
    double dwx = ee_pos[0] - wrist_pos[0];
    double dwy = ee_pos[1] - wrist_pos[1];
    double dwz = ee_pos[2] - wrist_pos[2];
    out->wrist_length_m = sqrt(dwx * dwx + dwy * dwy + dwz * dwz);

    // Base position and kinematic reach directly from the loaded MuJoCo link chain.
    if (ctx->n_chain_bodies > 0) {
        const double* b0 = ctx->d->xpos + 3 * ctx->chain_body_id[0];
        out->base_pos[0] = b0[0];
        out->base_pos[1] = b0[1];
        out->base_pos[2] = b0[2];
        double reach = 0.0;
        // Skip vertical base pedestal (body 0 -> shoulder body 1) when summing horizontal reach.
        int start_idx = (ctx->n_chain_bodies >= 3) ? 1 : 0;
        for (int i = start_idx; i + 1 < ctx->n_chain_bodies; ++i) {
            const double* pa = ctx->d->xpos + 3 * ctx->chain_body_id[i];
            const double* pb = ctx->d->xpos + 3 * ctx->chain_body_id[i + 1];
            double dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
            reach += sqrt(dx * dx + dy * dy + dz * dz);
        }
        const double* plast = ctx->d->xpos + 3 * ctx->chain_body_id[ctx->n_chain_bodies - 1];
        double ex = ee_pos[0] - plast[0], ey = ee_pos[1] - plast[1], ez = ee_pos[2] - plast[2];
        reach += sqrt(ex * ex + ey * ey + ez * ez);
        out->max_reach_m = reach;
    }

    // Palm half-width & palm radius directly from ee_body's extracted collision capsules.
    double max_palm_half = 0.0;
    double palm_rad = 0.0;
    double min_finger_z_along_ee = 1e9;
    double max_finger_z_along_ee = -1e9;
    double finger_half_thick = 0.0;

    for (int i = 0; i < ctx->n_capsules; ++i) {
        const LocalCapsule* lc = &ctx->capsules[i];
        out->capsules[i].body_index = lc->body_id;
        out->capsules[i].body_group = lc->body_group;
        out->capsules[i].is_finger = lc->is_finger;
        out->capsules[i].radius_m = lc->radius_m;
        memcpy(out->capsules[i].p0_local, lc->p0_local, 3 * sizeof(float));
        memcpy(out->capsules[i].p1_local, lc->p1_local, 3 * sizeof(float));
        memcpy(out->capsules[i].name, lc->name, sizeof(lc->name));

        if (lc->body_id == ctx->ee_body_id) {
            double dx = lc->p1_local[0] - lc->p0_local[0];
            double dy = lc->p1_local[1] - lc->p0_local[1];
            double dz = lc->p1_local[2] - lc->p0_local[2];
            double half_span = 0.5 * sqrt(dx * dx + dy * dy + dz * dz) + lc->radius_m;
            if (half_span > max_palm_half) max_palm_half = half_span;
            if (lc->radius_m > palm_rad) palm_rad = lc->radius_m;
        }
        if (lc->is_finger) {
            float w0[3], w1[3];
            mat3_mul_vec3_f32(ctx->d->xmat + 9 * lc->body_id, ctx->d->xpos + 3 * lc->body_id, lc->p0_local, w0);
            mat3_mul_vec3_f32(ctx->d->xmat + 9 * lc->body_id, ctx->d->xpos + 3 * lc->body_id, lc->p1_local, w1);
            double proj0 = (w0[0] - ee_pos[0]) * z_ee[0] + (w0[1] - ee_pos[1]) * z_ee[1] + (w0[2] - ee_pos[2]) * z_ee[2];
            double proj1 = (w1[0] - ee_pos[0]) * z_ee[0] + (w1[1] - ee_pos[1]) * z_ee[1] + (w1[2] - ee_pos[2]) * z_ee[2];
            double lo = fmin(proj0, proj1) - lc->radius_m;
            double hi = fmax(proj0, proj1) + lc->radius_m;
            if (lo < min_finger_z_along_ee) min_finger_z_along_ee = lo;
            if (hi > max_finger_z_along_ee) max_finger_z_along_ee = hi;
            if (lc->radius_m > 0.002 && lc->radius_m < 0.03) finger_half_thick = lc->radius_m;
        }
    }

    out->palm_half_width_m = max_palm_half;
    out->gripper_palm_radius_m = palm_rad;
    out->gripper_finger_half_thick_m = finger_half_thick;

    compute_joint_sweep_radii(ctx, ctx->d, out->joint_sweep_radius_m, out->joint_ee_radius_m);

    // Usable finger throat depth from finger mounting base (hand palm bottom) to ee_tip.
    double throat_depth = (min_finger_z_along_ee < 0.0) ? fabs(min_finger_z_along_ee) : 0.0;
    if (ctx->n_fingers > 0) {
        const double* fpos = ctx->d->xpos + 3 * ctx->finger_body_id[0];
        double df = (ee_pos[0] - fpos[0]) * z_ee[0] + (ee_pos[1] - fpos[1]) * z_ee[1] + (ee_pos[2] - fpos[2]) * z_ee[2];
        if (fabs(df) > throat_depth) throat_depth = fabs(df);
    }
    out->gripper_finger_length_m = throat_depth;
    // Finger tip protrusion past ee_tip along +Z_ee (never lets tips smack the table!).
    out->gripper_tip_overhang_m = (max_finger_z_along_ee > 0.0) ? max_finger_z_along_ee : 0.0;
}

void fulcrum_mj_get_state(const FulcrumMj* ctx, FulcrumMjState* out) {
    out->timestamp_s = ctx->d->time;
    out->dof = ctx->dof;
    out->_pad = 0;
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        if (i < ctx->dof) {
            out->q[i] = ctx->d->qpos[ctx->qpos_adr[i]];
            out->qdot[i] = ctx->d->qvel[ctx->dof_adr[i]];
        } else {
            out->q[i] = 0.0;
            out->qdot[i] = 0.0;
        }
    }
    double jaw = 0.0;
    for (int f = 0; f < ctx->n_fingers; ++f) {
        jaw += ctx->d->qpos[ctx->finger_qpos[f]];
    }
    out->jaw_width_m = jaw;
}

static void fill_world_capsules_from_data(const FulcrumMj* ctx, const mjData* d, FulcrumMjWorldCapsule* out) {
    for (int i = 0; i < ctx->n_capsules; ++i) {
        const LocalCapsule* lc = &ctx->capsules[i];
        const double* bpos = d->xpos + 3 * lc->body_id;
        const double* bmat = d->xmat + 9 * lc->body_id;
        float w0[3], w1[3];
        mat3_mul_vec3_f32(bmat, bpos, lc->p0_local, w0);
        mat3_mul_vec3_f32(bmat, bpos, lc->p1_local, w1);
        out[i].ax = w0[0];
        out[i].ay = w0[1];
        out[i].az = w0[2];
        out[i].bx = w1[0];
        out[i].by = w1[1];
        out[i].bz = w1[2];
        out[i].rad = lc->radius_m;
        out[i].group = lc->body_group;
        out[i].is_finger = lc->is_finger;
        out[i]._pad = 0;
    }
}

/*
 * Ultra-fast CCD kinematics: NO mj_resetData, NO Jacobians, NO collision!
 * Updates ONLY arm q + live finger width and calls mj_kinematics (~3 us).
 */
/* Joint layout of the arm mirror: qpos addresses of the arm joints (`dof`) and live fingers. */
int fulcrum_mj_layout(const FulcrumMj* ctx, int32_t* arm_qpos_adr, int32_t* finger_qpos_adr) {
    for (int i = 0; i < ctx->dof; ++i) arm_qpos_adr[i] = ctx->qpos_adr[i];
    for (int f = 0; f < ctx->n_fingers; ++f) finger_qpos_adr[f] = ctx->finger_qpos[f];
    return ctx->n_fingers;
}

/* Copy the full live joint state (e.g. a mobile base / torso pose that places the arm, and objects) into the
   mirror. Arm entries are overwritten per FK query; this fixes everything the arm rides on. -1 on nq mismatch. */
int fulcrum_mj_sync_qpos(FulcrumMj* ctx, const double* qpos, int nq) {
    if (nq != ctx->m->nq) return -1;
    memcpy(ctx->d->qpos, qpos, (size_t)nq * sizeof(double));
    memcpy(ctx->dyn_d->qpos, qpos, (size_t)nq * sizeof(double));
    return 0;
}

/* Set the finger slide positions used by subsequent `fulcrum_mj_fk_capsules` calls. */
void fulcrum_mj_set_fingers(FulcrumMj* ctx, const double* finger_q) {
    for (int f = 0; f < ctx->n_fingers; ++f) ctx->d->qpos[ctx->finger_qpos[f]] = finger_q[f];
}

int fulcrum_mj_fk_capsules(
    FulcrumMj* ctx,
    const double* q,
    double ee_pos_out[3],
    double ee_mat_out[9],
    FulcrumMjWorldCapsule* caps_out
) {
    for (int i = 0; i < ctx->dof; ++i) {
        ctx->dyn_d->qpos[ctx->qpos_adr[i]] = q[i];
    }
    for (int f = 0; f < ctx->n_fingers; ++f) {
        ctx->dyn_d->qpos[ctx->finger_qpos[f]] = ctx->d->qpos[ctx->finger_qpos[f]];
    }
    mj_kinematics(ctx->m, ctx->dyn_d);
    memcpy(ee_pos_out, ctx->dyn_d->site_xpos + 3 * ctx->ee_site_id, 3 * sizeof(double));
    memcpy(ee_mat_out, ctx->dyn_d->site_xmat + 9 * ctx->ee_site_id, 9 * sizeof(double));
    fill_world_capsules_from_data(ctx, ctx->dyn_d, caps_out);
    return ctx->n_capsules;
}

static void fill_fk_from_data(FulcrumMj* ctx, mjData* d, FulcrumMjFk* out) {
    out->dof = ctx->dof;
    out->n_capsules = ctx->n_capsules;
    memcpy(out->ee_pos, d->site_xpos + 3 * ctx->ee_site_id, 3 * sizeof(double));
    memcpy(out->ee_mat, d->site_xmat + 9 * ctx->ee_site_id, 9 * sizeof(double));

    mj_jacSite(ctx->m, d, ctx->jacp_buf, ctx->jacr_buf, ctx->ee_site_id);
    int nv = ctx->m->nv;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < ctx->dof; ++c) {
            int dof = ctx->dof_adr[c];
            out->jp[r * ctx->dof + c] = ctx->jacp_buf[r * nv + dof];
            out->jr[r * ctx->dof + c] = ctx->jacr_buf[r * nv + dof];
        }
    }

    fill_world_capsules_from_data(ctx, d, out->capsules);

    // Expose mid-chain elbow/forearm link Jacobians only when redundant (dof > 6) for null-space repulsion.
    int n_rep = 0;
    if (ctx->dof > 6) {
        int start = ctx->n_chain_bodies >= 5 ? 3 : 1;
        int end = ctx->n_chain_bodies - 1; // up to wrist (exclude hand)
        for (int l = start; l < end && n_rep < MAX_CHAIN_BODIES; ++l) {
            int bid = ctx->chain_body_id[l];
            out->repulse_link_idx[n_rep] = l;
            memcpy(out->repulse_pos + 3 * n_rep, d->xpos + 3 * bid, 3 * sizeof(double));
            mj_jacBody(ctx->m, d, ctx->jacp_buf, NULL, bid);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < ctx->dof; ++c) {
                    int dof = ctx->dof_adr[c];
                    out->repulse_jacp[(n_rep * 3 + r) * ctx->dof + c] = ctx->jacp_buf[r * nv + dof];
                }
            }
            n_rep++;
        }
    }
    out->n_repulse_links = n_rep;
}

void fulcrum_mj_fk(FulcrumMj* ctx, const double* q, FulcrumMjFk* out) {
    for (int i = 0; i < ctx->dof; ++i) {
        ctx->dyn_d->qpos[ctx->qpos_adr[i]] = q[i];
    }
    for (int f = 0; f < ctx->n_fingers; ++f) {
        ctx->dyn_d->qpos[ctx->finger_qpos[f]] = ctx->d->qpos[ctx->finger_qpos[f]];
    }
    mj_kinematics(ctx->m, ctx->dyn_d);
    mj_comPos(ctx->m, ctx->dyn_d);
    fill_fk_from_data(ctx, ctx->dyn_d, out);
}

static void compute_collision_free_dynamics(
    FulcrumMj* ctx,
    const double* q,
    const double* qdot,
    double* out_m,
    double* out_h
) {
    for (int i = 0; i < ctx->dof; ++i) {
        ctx->dyn_d->qpos[ctx->qpos_adr[i]] = q[i];
        ctx->dyn_d->qvel[ctx->dof_adr[i]] = qdot[i];
    }
    for (int f = 0; f < ctx->n_fingers; ++f) {
        ctx->dyn_d->qpos[ctx->finger_qpos[f]] = ctx->d->qpos[ctx->finger_qpos[f]];
        ctx->dyn_d->qvel[ctx->m->jnt_dofadr[ctx->finger_jnt_id[f]]] = 0.0;
    }
    // Exact collision-free rigid-body dynamics: NO mj_resetData, NO mesh collision, NO constraints!
    mj_kinematics(ctx->m, ctx->dyn_d);
    mj_comPos(ctx->m, ctx->dyn_d);
    mj_crb(ctx->m, ctx->dyn_d);
    mj_comVel(ctx->m, ctx->dyn_d);
    mj_passive(ctx->m, ctx->dyn_d);
    mj_rne(ctx->m, ctx->dyn_d, 0, ctx->dyn_d->qfrc_bias);
    mj_fullM(ctx->m, ctx->dyn_d, ctx->full_m_buf);

    int nv = ctx->m->nv;
    for (int r = 0; r < ctx->dof; ++r) {
        int dr = ctx->dof_adr[r];
        out_h[r] = ctx->dyn_d->qfrc_bias[dr] - ctx->dyn_d->qfrc_passive[dr];
        for (int c = 0; c < ctx->dof; ++c) {
            out_m[r * ctx->dof + c] = ctx->full_m_buf[dr * nv + ctx->dof_adr[c]];
        }
    }
}

void fulcrum_mj_dynamics(
    FulcrumMj* ctx,
    const double* q,
    const double* qdot,
    double* out_m,
    double* out_h
) {
    compute_collision_free_dynamics(ctx, q, qdot, out_m, out_h);
}

/*
 * Single fused 1 kHz control-loop call: computes live state + exact FK + collision-free M/h
 * in ONE pass on dyn_d (~15-25 us even on 67-mesh Franka Panda!).
 */
void fulcrum_mj_live_kin_and_dyn(
    FulcrumMj* ctx,
    FulcrumMjState* out_state,
    FulcrumMjFk* out_fk,
    double* out_m,
    double* out_h
) {
    fulcrum_mj_get_state(ctx, out_state);
    compute_collision_free_dynamics(ctx, out_state->q, out_state->qdot, out_m, out_h);
    fill_fk_from_data(ctx, ctx->dyn_d, out_fk);
}

void fulcrum_mj_step_torque(FulcrumMj* ctx, const double* tau, double gripper_width_m) {
    for (int i = 0; i < ctx->dof; ++i) {
        if (ctx->act_id[i] >= 0) {
            ctx->d->ctrl[ctx->act_id[i]] = tau[i];
        }
    }
    apply_gripper_ctrl(ctx, gripper_width_m);
    mj_step(ctx->m, ctx->d);
}

int fulcrum_mj_list_scene_objects(const FulcrumMj* ctx, FulcrumMjSceneBody* out, int max_count) {
    int n = 0;
    const mjModel* m = ctx->m;
    for (int b = 1; b < m->nbody && n < max_count; ++b) {
        const char* name = mj_id2name(m, mjOBJ_BODY, b);
        if (!name || strncmp(name, "obj_", 4) != 0) continue;
        int gstart = m->body_geomadr[b];
        int gnum = m->body_geomnum[b];
        if (gstart < 0 || gnum <= 0) continue;

        // Compute exact body-local bounding box across all geoms on this object (handles boxes,
        // cylinders, hollow multi-stave pitchers/bowls, and articulated drawer handles!).
        double bmin[3] = {1e9, 1e9, 1e9};
        double bmax[3] = {-1e9, -1e9, -1e9};
        for (int g = gstart; g < gstart + gnum; ++g) {
            const double* gp = m->geom_pos + 3 * g;
            const double* gs = m->geom_size + 3 * g;
            double hx = gs[0], hy = gs[1], hz = gs[2];
            if (m->geom_type[g] == mjGEOM_CYLINDER || m->geom_type[g] == mjGEOM_CAPSULE) {
                hx = gs[0];
                hy = gs[0];
                hz = gs[1] + (m->geom_type[g] == mjGEOM_CAPSULE ? gs[0] : 0.0);
            } else if (m->geom_type[g] == mjGEOM_SPHERE) {
                hx = gs[0];
                hy = gs[0];
                hz = gs[0];
            }
            if (gp[0] - hx < bmin[0]) bmin[0] = gp[0] - hx;
            if (gp[0] + hx > bmax[0]) bmax[0] = gp[0] + hx;
            if (gp[1] - hy < bmin[1]) bmin[1] = gp[1] - hy;
            if (gp[1] + hy > bmax[1]) bmax[1] = gp[1] + hy;
            if (gp[2] - hz < bmin[2]) bmin[2] = gp[2] - hz;
            if (gp[2] + hz > bmax[2]) bmax[2] = gp[2] + hz;
        }
        double lc[3] = {0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])};
        double he[3] = {0.5 * (bmax[0] - bmin[0]), 0.5 * (bmax[1] - bmin[1]), 0.5 * (bmax[2] - bmin[2])};
        const double* bpos = ctx->d->xpos + 3 * b;
        const double* bmat = ctx->d->xmat + 9 * b;
        out[n].center[0] = (float)(bpos[0] + bmat[0] * lc[0] + bmat[1] * lc[1] + bmat[2] * lc[2]);
        out[n].center[1] = (float)(bpos[1] + bmat[3] * lc[0] + bmat[4] * lc[1] + bmat[5] * lc[2]);
        out[n].center[2] = (float)(bpos[2] + bmat[6] * lc[0] + bmat[7] * lc[1] + bmat[8] * lc[2]);
        out[n].quat[0] = (float)ctx->d->xquat[4 * b + 0];
        out[n].quat[1] = (float)ctx->d->xquat[4 * b + 1];
        out[n].quat[2] = (float)ctx->d->xquat[4 * b + 2];
        out[n].quat[3] = (float)ctx->d->xquat[4 * b + 3];
        out[n].half_extents[0] = (float)he[0];
        out[n].half_extents[1] = (float)he[1];
        out[n].half_extents[2] = (float)he[2];
        strncpy(out[n].name, name, 31);
        out[n].name[31] = '\0';
        n++;
    }
    return n;
}

/* Put a body somewhere at rest: a free object, or a clamped (mocap) fixture. NULL quat keeps the turn. */
static int place_body(FulcrumMj* ctx, const char* name, const double pos[3], const double* quat) {
    const mjModel* m = ctx->m;
    mjData* d = ctx->d;
    int b = mj_name2id(m, mjOBJ_BODY, name);
    if (b < 0) return -1;
    double *p, *q;
    int j = m->body_jntadr[b];
    if (m->body_mocapid[b] >= 0) {
        p = d->mocap_pos + 3 * m->body_mocapid[b];
        q = d->mocap_quat + 4 * m->body_mocapid[b];
    } else if (j >= 0 && m->jnt_type[j] == mjJNT_FREE) {
        p = d->qpos + m->jnt_qposadr[j];
        q = p + 3;
        for (int k = 0; k < 6; ++k) d->qvel[m->jnt_dofadr[j] + k] = 0.0;
    } else {
        return -2;
    }
    for (int k = 0; k < 3; ++k) p[k] = pos[k];
    for (int k = 0; quat && k < 4; ++k) q[k] = quat[k];
    mj_forward(m, d);
    return 0;
}

int fulcrum_mj_nudge_body(FulcrumMj* ctx, const char* body_name, double x, double y, double z) {
    const double pos[3] = {x, y, z};
    return place_body(ctx, body_name, pos, NULL);
}

int fulcrum_mj_nudge_body_pose(
    FulcrumMj* ctx,
    const char* body_name,
    double x,
    double y,
    double z,
    double yaw_rad
) {
    const double pos[3] = {x, y, z};
    const double quat[4] = {cos(0.5 * yaw_rad), 0.0, 0.0, sin(0.5 * yaw_rad)};
    return place_body(ctx, body_name, pos, quat);
}

/* World pose of any body: position, then quaternion (w first). */
int fulcrum_mj_body_pose(const FulcrumMj* ctx, const char* body_name, double out[7]) {
    int b = mj_name2id(ctx->m, mjOBJ_BODY, body_name);
    if (b < 0) return -1;
    for (int k = 0; k < 3; ++k) out[k] = ctx->d->xpos[3 * b + k];
    for (int k = 0; k < 4; ++k) out[3 + k] = ctx->d->xquat[4 * b + k];
    return 0;
}

/* Sliding friction of a body, which then decides alone in every contact of that body. */
int fulcrum_mj_set_friction(FulcrumMj* ctx, const char* body_name, double mu) {
    int b = mj_name2id(ctx->m, mjOBJ_BODY, body_name);
    if (b < 0) return -1;
    for (int g = ctx->m->body_geomadr[b], n = ctx->m->body_geomnum[b]; n > 0; ++g, --n) {
        ctx->m->geom_friction[3 * g] = mu;
        ctx->m->geom_priority[g] = 1;
    }
    return 0;
}

static int root_body(const mjModel* m, int b);

/* Cloth that this body is a point of, or -1. */
static int cloth_of(const mjModel* m, int b) {
    for (int f = 0; f < m->nflex; ++f) {
        for (int v = m->flex_vertadr[f], n = m->flex_vertnum[f]; n > 0; ++v, --n) {
            if (m->flex_vertbodyid[v] == b) return f;
        }
    }
    return -1;
}

/* 1 when any robot arm in the scene touches the body or its children, or the cloth it is a point of. */
int fulcrum_mj_robot_touches(const FulcrumMj* ctx, const char* body_name) {
    const mjModel* m = ctx->m;
    int b = mj_name2id(m, mjOBJ_BODY, body_name);
    if (b < 0) return -1;
    int arms[2] = {root_body(m, ctx->ee_body_id), mj_name2id(m, mjOBJ_BODY, "h_link0")};
    const int cloth = cloth_of(m, b);
    for (int c = 0; c < ctx->d->ncon; ++c) {
        const mjContact* k = ctx->d->contact + c;
        for (int s = 0; s < 2; ++s) {
            if (k->geom[1 - s] < 0 || k->exclude) continue;
            int other = root_body(m, m->geom_bodyid[k->geom[1 - s]]);
            int mine = k->geom[s] >= 0 ? body_is_ancestor_or_self(m, b, m->geom_bodyid[k->geom[s]])
                                       : (cloth >= 0 && k->flex[s] == cloth);
            if (mine
                && (other == arms[0] || (arms[1] >= 0 && other == arms[1]))) {
                return 1;
            }
        }
    }
    return 0;
}

/* Largest force (N) with which the robot, or a thing between both of its fingers, presses on anything else but the
 * table right now, or -1 if that cannot be told. `name` gets the body that is pressed most. */
double fulcrum_mj_push_force(const FulcrumMj* ctx, const char** name) {
    const mjModel* m = ctx->m;
    const int arm = root_body(m, ctx->ee_body_id);
    if (ctx->n_fingers < 1) return -1.0;
    double(*push)[3] = calloc((size_t)m->nbody, sizeof *push);
    int* fingers = calloc((size_t)m->nbody, sizeof *fingers);
    if (!push || !fingers) {
        free(push);
        free(fingers);
        return -1.0;
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (int c = 0; c < ctx->d->ncon; ++c) {
            const mjContact* k = ctx->d->contact + c;
            if (k->exclude || k->geom[0] < 0 || k->geom[1] < 0) continue;
            for (int s = 0; s < 2; ++s) {
                const int from = m->geom_bodyid[k->geom[s]];
                const int to = root_body(m, m->geom_bodyid[k->geom[1 - s]]);
                const int by_arm = root_body(m, from) == arm;
                if (to == 0 || to == arm) continue;
                if (pass == 0) {
                    if (!by_arm) continue;
                    for (int f = 0; f < ctx->n_fingers; ++f) {
                        if (from == ctx->finger_body_id[f]) fingers[to] |= 1 << f;
                    }
                } else if (fingers[to] != 3 && (by_arm || fingers[root_body(m, from)] == 3)) {
                    mjtNum f[6], w[3];
                    mj_contactForce(m, ctx->d, c, f);
                    mju_mulMatTVec(w, k->frame, f, 3, 3);
                    for (int a = 0; a < 3; ++a) push[to][a] += s == 0 ? w[a] : -w[a];
                }
            }
        }
    }
    double most = 0.0;
    for (int b = 0; b < m->nbody; ++b) {
        const double n = mju_norm3(push[b]);
        if (n > most) {
            most = n;
            *name = mj_id2name(m, mjOBJ_BODY, b);
        }
    }
    free(push);
    free(fingers);
    return most;
}

int fulcrum_mj_set_qpos(FulcrumMj* ctx, const double* qpos, int nq) {
    if (nq != ctx->m->nq) return -1;
    memcpy(ctx->d->qpos, qpos, (size_t)nq * sizeof(double));
    memset(ctx->d->qvel, 0, (size_t)ctx->m->nv * sizeof(double));
    mj_forward(ctx->m, ctx->d);
    return 0;
}

double fulcrum_mj_get_joint_qpos(const FulcrumMj* ctx, const char* joint_name) {
    int j = mj_name2id(ctx->m, mjOBJ_JOINT, joint_name);
    if (j < 0) return -999.0;
    return ctx->d->qpos[ctx->m->jnt_qposadr[j]];
}

int fulcrum_mj_count_beads_in_region(
    const FulcrumMj* ctx,
    double cx,
    double cy,
    double radius_m,
    double max_z
) {
    int count = 0;
    for (int b = 1; b < ctx->m->nbody; ++b) {
        const char* name = mj_id2name(ctx->m, mjOBJ_BODY, b);
        if (!name || strncmp(name, "liquid_", 7) != 0) continue;
        double dx = ctx->d->xpos[3 * b + 0] - cx;
        double dy = ctx->d->xpos[3 * b + 1] - cy;
        double bz = ctx->d->xpos[3 * b + 2];
        if (dx * dx + dy * dy <= radius_m * radius_m && bz >= 0.0 && bz <= max_z) {
            count++;
        }
    }
    return count;
}

/*
 * Real pinhole depth camera renderer via MuJoCo's native C `mj_multiRay` (100% headless,
 * zero OpenGL context needed, zero peeking at `obj_*` body names or ground-truth poses!).
 * Writes metric Z-depth (`out_depth[h * w]`) in camera frame (-Z forward, +Y up) and exact
 * camera intrinsics/extrinsics for C11/NEON unprojection (`fulcrum_unproject_depth_mask_robot_f32`).
 */
/* Surface colour under one lamp and soft room light, and opacity. geom < -1 is cloth number -2-geom. */
static void shade_pixel(const mjModel* m, int geom, const mjtNum n[3], float out[4]) {
    static const double lamp[3] = {0.36, 0.24, 0.90};
    const float* c = NULL;
    if (geom >= 0) {
        /* As in MuJoCo's own pictures, a colour given to the geom itself wins over its material. */
        c = m->geom_rgba + 4 * geom;
        const int plain = c[0] == 0.5f && c[1] == 0.5f && c[2] == 0.5f && c[3] == 1.0f;
        if (plain && m->geom_matid[geom] >= 0) c = m->mat_rgba + 4 * m->geom_matid[geom];
    } else if (geom < -1) {
        c = m->flex_rgba + 4 * (-2 - geom);
    }
    double facing = n[0] * lamp[0] + n[1] * lamp[1] + n[2] * lamp[2];
    if (geom < -1) facing = fabs(facing);
    const double light = 0.45 + 0.55 * (facing > 0.0 ? facing : 0.0);
    for (int k = 0; k < 3; ++k) out[k] = c ? (float)(c[k] * light) : 0.0f;
    out[3] = c ? c[3] : 1.0f;
}

int fulcrum_mj_render_depth_raycast(
    const FulcrumMj* ctx,
    const char* cam_name,
    int width,
    int height,
    float* out_depth,
    float* out_fx,
    float* out_fy,
    float* out_cx,
    float* out_cy,
    float out_cam_pos[3],
    float out_cam_rot[9],
    float* out_rgba
) {
    if (!ctx || !cam_name || !out_depth || width <= 0 || height <= 0) return -1;
    int cid = mj_name2id(ctx->m, mjOBJ_CAMERA, cam_name);
    if (cid < 0) return -2;

    const double* cpos = ctx->d->cam_xpos + 3 * cid;
    const double* cmat = ctx->d->cam_xmat + 9 * cid;
    const double fovy = ctx->m->cam_fovy[cid] * (M_PI / 180.0);
    const double fy = 0.5 * (double)height / tan(0.5 * fovy);
    const double fx = fy;
    const double cx = 0.5 * (double)width;
    const double cy = 0.5 * (double)height;

    const int nray = width * height;
    mjtNum* vecs = (mjtNum*)malloc((size_t)(3 * nray) * sizeof(mjtNum));
    mjtNum* dists = (mjtNum*)malloc((size_t)nray * sizeof(mjtNum));
    float* cos_z = (float*)malloc((size_t)nray * sizeof(float));
    int* geoms = out_rgba ? (int*)malloc((size_t)nray * sizeof(int)) : NULL;
    mjtNum* normals = out_rgba ? (mjtNum*)calloc((size_t)(3 * nray), sizeof(mjtNum)) : NULL;
    if (!vecs || !dists || !cos_z || (out_rgba && (!geoms || !normals))) {
        free(vecs);
        free(dists);
        free(cos_z);
        free(geoms);
        free(normals);
        return -3;
    }

    for (int v = 0; v < height; ++v) {
        const double ry = -((double)v - cy) / fy;
        for (int u = 0; u < width; ++u) {
            const int idx = v * width + u;
            const double rx = ((double)u - cx) / fx;
            const double rz = -1.0;
            const double inv_n = 1.0 / sqrt(rx * rx + ry * ry + 1.0);
            const double dx = rx * inv_n;
            const double dy = ry * inv_n;
            const double dz = rz * inv_n;
            cos_z[idx] = (float)(-dz);
            vecs[3 * idx + 0] = cmat[0] * dx + cmat[1] * dy + cmat[2] * dz;
            vecs[3 * idx + 1] = cmat[3] * dx + cmat[4] * dy + cmat[5] * dz;
            vecs[3 * idx + 2] = cmat[6] * dx + cmat[7] * dy + cmat[8] * dz;
        }
    }

    // Cast against physical/collision geoms (groups 0, 1, 3; skips high-poly visual-only group 2).
    // Exclude the body the camera is mounted on (so e.g. `wrist_cam` never self-occludes on `hand`).
    const mjtByte geomgroup[6] = {1, 1, 0, 1, 0, 0};
    int bodyexclude = (ctx->m->cam_bodyid[cid] > 0) ? ctx->m->cam_bodyid[cid] : -1;
    mj_multiRay(ctx->m, ctx->d, cpos, vecs, geomgroup, 1, bodyexclude, geoms, dists, normals, nray, 2.5);
    // The ray caster above does not know cloth.
    for (int f = 0; f < ctx->m->nflex; ++f) {
        for (int i = 0; i < nray; ++i) {
            mjtNum hit[3] = {0, 0, 1};
            mjtNum r = mj_rayFlex(ctx->m, ctx->d, 0, 0, 0, 1, 0, f, cpos, vecs + 3 * i, NULL, normals ? hit : NULL);
            if (r < 0 || (dists[i] >= 0 && r >= dists[i])) continue;
            dists[i] = r;
            if (geoms) {
                geoms[i] = -2 - f;
                for (int k = 0; k < 3; ++k) normals[3 * i + k] = hit[k];
            }
        }
    }

    for (int i = 0; i < nray; ++i) {
        if (dists[i] > 0.04) {
            out_depth[i] = (float)dists[i] * cos_z[i];
        } else {
            out_depth[i] = 0.0f;
        }
        if (out_rgba) shade_pixel(ctx->m, geoms[i], normals + 3 * i, out_rgba + 4 * i);
    }

    free(vecs);
    free(dists);
    free(cos_z);
    free(geoms);
    free(normals);

    if (out_fx) *out_fx = (float)fx;
    if (out_fy) *out_fy = (float)fy;
    if (out_cx) *out_cx = (float)cx;
    if (out_cy) *out_cy = (float)cy;
    if (out_cam_pos) {
        out_cam_pos[0] = (float)cpos[0];
        out_cam_pos[1] = (float)cpos[1];
        out_cam_pos[2] = (float)cpos[2];
    }
    if (out_cam_rot) {
        for (int i = 0; i < 9; ++i) out_cam_rot[i] = (float)cmat[i];
    }
    return 0;
}

/* Put a named joint at `q` at rest and make its same-named position actuator (`act_name`) hold it there. */
/* Set a joint and, unless act_name is NULL, the target of its motor. */
int fulcrum_mj_place_joint(FulcrumMj* ctx, const char* joint_name, const char* act_name, double q) {
    int j = mj_name2id(ctx->m, mjOBJ_JOINT, joint_name);
    int a = act_name ? mj_name2id(ctx->m, mjOBJ_ACTUATOR, act_name) : -1;
    if (j < 0 || (act_name && a < 0)) return -1;
    ctx->d->qpos[ctx->m->jnt_qposadr[j]] = q;
    ctx->d->qvel[ctx->m->jnt_dofadr[j]] = 0.0;
    if (a >= 0) ctx->d->ctrl[a] = q;
    mj_forward(ctx->m, ctx->d);
    return 0;
}

/* Position target of a named actuator, applied at the next step. */
int fulcrum_mj_set_target(FulcrumMj* ctx, const char* act_name, double value) {
    int a = mj_name2id(ctx->m, mjOBJ_ACTUATOR, act_name);
    if (a < 0) return -1;
    ctx->d->ctrl[a] = value;
    return 0;
}

/* Whole joint state, for exact replay. Returns nq. */
int fulcrum_mj_get_qpos(const FulcrumMj* ctx, double* out, int max_count) {
    for (int i = 0; i < ctx->m->nq && i < max_count; ++i) out[i] = ctx->d->qpos[i];
    return ctx->m->nq;
}

double fulcrum_mj_get_joint_qvel(const FulcrumMj* ctx, const char* joint_name) {
    int j = mj_name2id(ctx->m, mjOBJ_JOINT, joint_name);
    return j < 0 ? 0.0 : ctx->d->qvel[ctx->m->jnt_dofadr[j]];
}

/* Kinematic root of body `b` (child of the world). */
static int root_body(const mjModel* m, int b) {
    while (b > 0 && m->body_parentid[b] != 0) b = m->body_parentid[b];
    return b;
}

/* True mesh-to-mesh gap between the arm tree and the tree rooted at `other_root`, capped at `cap_m`.
   For auditing only: arm geoms do not collide in these models, so contact would otherwise go unnoticed. */
double fulcrum_mj_tree_gap(const FulcrumMj* ctx, const char* other_root, double cap_m) {
    const mjModel* m = ctx->m;
    const int other = mj_name2id(m, mjOBJ_BODY, other_root);
    if (other < 0) return -1.0;
    const int arm = root_body(m, ctx->ee_body_id);
    double best = cap_m;
    for (int g = 0; g < m->ngeom; ++g) {
        if (m->geom_group[g] == 2 || root_body(m, m->geom_bodyid[g]) != arm) continue;
        for (int h = 0; h < m->ngeom; ++h) {
            if (m->geom_group[h] == 2 || root_body(m, m->geom_bodyid[h]) != other) continue;
            double c = 0.0;
            for (int k = 0; k < 3; ++k) {
                double e = ctx->d->geom_xpos[3 * g + k] - ctx->d->geom_xpos[3 * h + k];
                c += e * e;
            }
            if (sqrt(c) - m->geom_rbound[g] - m->geom_rbound[h] >= best) continue;
            double gap = mj_geomDistance(m, ctx->d, g, h, best, NULL);
            if (gap < best) best = gap;
        }
    }
    return best;
}

/* Discover all world-mounted fixed depth cameras directly from mjModel (zero hardcoded camera names). */
int fulcrum_mj_list_fixed_cameras(const FulcrumMj* ctx, char out_names[][32], int max_count) {
    if (!ctx || !out_names || max_count <= 0) return 0;
    int count = 0;
    for (int c = 0; c < ctx->m->ncam && count < max_count; ++c) {
        if (ctx->m->cam_bodyid[c] != 0) continue;
        const char* cname = mj_id2name(ctx->m, mjOBJ_CAMERA, c);
        if (!cname || !cname[0]) continue;
        memset(out_names[count], 0, 32);
        strncpy(out_names[count], cname, 31);
        count++;
    }
    return count;
}
