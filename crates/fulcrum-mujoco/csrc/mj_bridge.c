/*
 * Direct C11 MuJoCo C-API bridge for Fulcrum (zero Python on the 1 kHz control loop).
 * Extracts robot limits and collision capsule geometry directly from mjModel.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define MAX_ARM_DOF 7
#define MAX_ARM_LINKS 9

static const char* ARM_JOINT_NAMES[MAX_ARM_DOF] = {
    "j1", "j2", "j3", "j4", "j5", "j6", "j7"
};
static const char* ARM_ACT_NAMES[MAX_ARM_DOF] = {
    "a1", "a2", "a3", "a4", "a5", "a6", "a7"
};
static const char* ARM_LINK_NAMES[MAX_ARM_LINKS] = {
    "link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"
};

typedef struct {
    mjModel* m;
    mjData* d;
    mjData* dyn_d;
    int ee_site_id;
    int qpos_adr[MAX_ARM_DOF];
    int dof_adr[MAX_ARM_DOF];
    int act_id[MAX_ARM_DOF];
    int finger_qpos[2];
    int grip_act_id;
    int link_body_id[MAX_ARM_LINKS];
    float link_radius[MAX_ARM_LINKS];
    double* jacp_buf;
    double* jacr_buf;
    double* full_m_buf;
} FulcrumMj;

typedef struct {
    double timestamp_s;
    double q[MAX_ARM_DOF];
    double qdot[MAX_ARM_DOF];
    double jaw_width_m;
} FulcrumMjState;

typedef struct {
    double ee_pos[3];
    double ee_mat[9];
    double jp[3 * MAX_ARM_DOF];
    double jr[3 * MAX_ARM_DOF];
    double link_pos[MAX_ARM_LINKS * 3];
    float link_radius[MAX_ARM_LINKS];
    double link_jacp[MAX_ARM_LINKS * 3 * MAX_ARM_DOF];
} FulcrumMjFk;

typedef struct {
    double q_min[MAX_ARM_DOF];
    double q_max[MAX_ARM_DOF];
    double torque_limit[MAX_ARM_DOF];
    double dt;
    float link_radius[MAX_ARM_LINKS];
} FulcrumMjLimits;

typedef struct {
    float center[3];
    float half_extents[3];
    float quat[4];
    char name[32];
} FulcrumMjSceneBody;

FulcrumMj* fulcrum_mj_create_from_xml(const char* xml, char* err_buf, int err_len) {
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    mj_addBufferVFS(&vfs, "scene.xml", xml, (int)strlen(xml));
    mjModel* m = mj_loadXML("scene.xml", &vfs, err_buf, err_len);
    mj_deleteVFS(&vfs);
    if (!m) {
        return NULL;
    }

    FulcrumMj* ctx = (FulcrumMj*)calloc(1, sizeof(FulcrumMj));
    ctx->m = m;
    ctx->d = mj_makeData(m);
    ctx->dyn_d = mj_makeData(m);
    ctx->ee_site_id = mj_name2id(m, mjOBJ_SITE, "ee_tip");
    ctx->grip_act_id = mj_name2id(m, mjOBJ_ACTUATOR, "grip_act");
    ctx->finger_qpos[0] = m->jnt_qposadr[mj_name2id(m, mjOBJ_JOINT, "finger_left")];
    ctx->finger_qpos[1] = m->jnt_qposadr[mj_name2id(m, mjOBJ_JOINT, "finger_right")];

    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        int jid = mj_name2id(m, mjOBJ_JOINT, ARM_JOINT_NAMES[i]);
        ctx->qpos_adr[i] = m->jnt_qposadr[jid];
        ctx->dof_adr[i] = m->jnt_dofadr[jid];
        ctx->act_id[i] = mj_name2id(m, mjOBJ_ACTUATOR, ARM_ACT_NAMES[i]);
    }

    // Derive link collision capsule radii directly from MuJoCo geom sizes (zero hardcoded radii!).
    for (int i = 0; i < MAX_ARM_LINKS; ++i) {
        int bid = mj_name2id(m, mjOBJ_BODY, ARM_LINK_NAMES[i]);
        ctx->link_body_id[i] = bid;
        float max_r = 0.02f;
        if (bid >= 0) {
            int gstart = m->body_geomadr[bid];
            int gnum = m->body_geomnum[bid];
            for (int g = gstart; g < gstart + gnum; ++g) {
                float r = (float)m->geom_size[3 * g];
                if (r > max_r) max_r = r;
            }
        }
        ctx->link_radius[i] = max_r;
    }

    ctx->jacp_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    ctx->jacr_buf = (double*)calloc((size_t)(3 * m->nv), sizeof(double));
    ctx->full_m_buf = (double*)calloc((size_t)(m->nv * m->nv), sizeof(double));
    mj_forward(ctx->m, ctx->d);
    return ctx;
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

void fulcrum_mj_reset(FulcrumMj* ctx, const double q_init[MAX_ARM_DOF], int settle_steps) {
    mj_resetData(ctx->m, ctx->d);
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        ctx->d->qpos[ctx->qpos_adr[i]] = q_init[i];
    }
    ctx->d->qpos[ctx->finger_qpos[0]] = 0.04;
    ctx->d->qpos[ctx->finger_qpos[1]] = 0.04;
    mj_forward(ctx->m, ctx->d);

    for (int s = 0; s < settle_steps; ++s) {
        mj_forward(ctx->m, ctx->d);
        for (int i = 0; i < MAX_ARM_DOF; ++i) {
            int dof = ctx->dof_adr[i];
            double qerr = q_init[i] - ctx->d->qpos[ctx->qpos_adr[i]];
            double tau = 60.0 * qerr - 12.0 * ctx->d->qvel[dof] + ctx->d->qfrc_bias[dof];
            ctx->d->ctrl[ctx->act_id[i]] = tau;
        }
        ctx->d->ctrl[ctx->grip_act_id] = 0.04;
        mj_step(ctx->m, ctx->d);
    }
    mj_forward(ctx->m, ctx->d);
}

void fulcrum_mj_get_limits(const FulcrumMj* ctx, FulcrumMjLimits* out) {
    out->dt = ctx->m->opt.timestep;
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        int jid = mj_name2id(ctx->m, mjOBJ_JOINT, ARM_JOINT_NAMES[i]);
        out->q_min[i] = ctx->m->jnt_range[2 * jid];
        out->q_max[i] = ctx->m->jnt_range[2 * jid + 1];
        int aid = ctx->act_id[i];
        out->torque_limit[i] = fabs(ctx->m->actuator_ctrlrange[2 * aid + 1]);
    }
    for (int i = 0; i < MAX_ARM_LINKS; ++i) {
        out->link_radius[i] = ctx->link_radius[i];
    }
}

void fulcrum_mj_get_state(const FulcrumMj* ctx, FulcrumMjState* out) {
    out->timestamp_s = ctx->d->time;
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        out->q[i] = ctx->d->qpos[ctx->qpos_adr[i]];
        out->qdot[i] = ctx->d->qvel[ctx->dof_adr[i]];
    }
    out->jaw_width_m = ctx->d->qpos[ctx->finger_qpos[0]] + ctx->d->qpos[ctx->finger_qpos[1]];
}

void fulcrum_mj_fk(FulcrumMj* ctx, const double q[MAX_ARM_DOF], FulcrumMjFk* out) {
    mj_resetData(ctx->m, ctx->dyn_d);
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        ctx->dyn_d->qpos[ctx->qpos_adr[i]] = q[i];
    }
    mj_kinematics(ctx->m, ctx->dyn_d);
    mj_comPos(ctx->m, ctx->dyn_d);

    memcpy(out->ee_pos, ctx->dyn_d->site_xpos + 3 * ctx->ee_site_id, 3 * sizeof(double));
    memcpy(out->ee_mat, ctx->dyn_d->site_xmat + 9 * ctx->ee_site_id, 9 * sizeof(double));

    mj_jacSite(ctx->m, ctx->dyn_d, ctx->jacp_buf, ctx->jacr_buf, ctx->ee_site_id);
    int nv = ctx->m->nv;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < MAX_ARM_DOF; ++c) {
            int dof = ctx->dof_adr[c];
            out->jp[r * MAX_ARM_DOF + c] = ctx->jacp_buf[r * nv + dof];
            out->jr[r * MAX_ARM_DOF + c] = ctx->jacr_buf[r * nv + dof];
        }
    }

    for (int l = 0; l < MAX_ARM_LINKS; ++l) {
        int bid = ctx->link_body_id[l];
        out->link_radius[l] = ctx->link_radius[l];
        if (bid >= 0) {
            memcpy(out->link_pos + 3 * l, ctx->dyn_d->xpos + 3 * bid, 3 * sizeof(double));
            mj_jacBody(ctx->m, ctx->dyn_d, ctx->jacp_buf, NULL, bid);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < MAX_ARM_DOF; ++c) {
                    int dof = ctx->dof_adr[c];
                    out->link_jacp[(l * 3 + r) * MAX_ARM_DOF + c] = ctx->jacp_buf[r * nv + dof];
                }
            }
        }
    }
}

void fulcrum_mj_dynamics(
    FulcrumMj* ctx,
    const double q[MAX_ARM_DOF],
    const double qdot[MAX_ARM_DOF],
    double out_m[MAX_ARM_DOF * MAX_ARM_DOF],
    double out_h[MAX_ARM_DOF]
) {
    mj_resetData(ctx->m, ctx->dyn_d);
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        ctx->dyn_d->qpos[ctx->qpos_adr[i]] = q[i];
        ctx->dyn_d->qvel[ctx->dof_adr[i]] = qdot[i];
    }
    mj_forward(ctx->m, ctx->dyn_d);
    mj_fullM(ctx->m, ctx->dyn_d, ctx->full_m_buf);
    int nv = ctx->m->nv;
    for (int r = 0; r < MAX_ARM_DOF; ++r) {
        int dr = ctx->dof_adr[r];
        out_h[r] = ctx->dyn_d->qfrc_bias[dr] - ctx->dyn_d->qfrc_passive[dr];
        for (int c = 0; c < MAX_ARM_DOF; ++c) {
            out_m[r * MAX_ARM_DOF + c] = ctx->full_m_buf[dr * nv + ctx->dof_adr[c]];
        }
    }
}

void fulcrum_mj_step_torque(FulcrumMj* ctx, const double tau[MAX_ARM_DOF], double gripper_width_m) {
    for (int i = 0; i < MAX_ARM_DOF; ++i) {
        ctx->d->ctrl[ctx->act_id[i]] = tau[i];
    }
    double half_w = 0.5 * gripper_width_m;
    if (half_w < 0.0) half_w = 0.0;
    if (half_w > 0.04) half_w = 0.04;
    ctx->d->ctrl[ctx->grip_act_id] = half_w;
    mj_step(ctx->m, ctx->d);
}

/*
 * Sample observable free-object geometries (name prefix "obj_") for depth-point synthesis
 * and test verification. Robot manipulation never receives these names; System 2 receives
 * unlabeled 3D point clouds + geometric clusters.
 */
int fulcrum_mj_list_scene_objects(const FulcrumMj* ctx, FulcrumMjSceneBody* out, int max_count) {
    int n = 0;
    for (int b = 1; b < ctx->m->nbody && n < max_count; ++b) {
        const char* name = mj_id2name(ctx->m, mjOBJ_BODY, b);
        if (!name || strncmp(name, "obj_", 4) != 0) continue;
        int g = ctx->m->body_geomadr[b];
        if (g < 0 || ctx->m->body_geomnum[b] <= 0) continue;
        out[n].center[0] = (float)ctx->d->xpos[3 * b + 0];
        out[n].center[1] = (float)ctx->d->xpos[3 * b + 1];
        out[n].center[2] = (float)ctx->d->xpos[3 * b + 2];
        out[n].quat[0] = (float)ctx->d->xquat[4 * b + 0];
        out[n].quat[1] = (float)ctx->d->xquat[4 * b + 1];
        out[n].quat[2] = (float)ctx->d->xquat[4 * b + 2];
        out[n].quat[3] = (float)ctx->d->xquat[4 * b + 3];
        out[n].half_extents[0] = (float)ctx->m->geom_size[3 * g + 0];
        out[n].half_extents[1] = (float)ctx->m->geom_size[3 * g + 1];
        out[n].half_extents[2] = (float)ctx->m->geom_size[3 * g + 2];
        strncpy(out[n].name, name, 31);
        out[n].name[31] = '\0';
        n += 1;
    }
    return n;
}

/* Simulate a human physically moving a tabletop object live during testing. */
int fulcrum_mj_nudge_body(FulcrumMj* ctx, const char* body_name, double x, double y, double z) {
    int bid = mj_name2id(ctx->m, mjOBJ_BODY, body_name);
    if (bid < 0) return -1;
    int jid = ctx->m->body_jntadr[bid];
    if (jid < 0 || ctx->m->jnt_type[jid] != mjJNT_FREE) return -2;
    int adr = ctx->m->jnt_qposadr[jid];
    ctx->d->qpos[adr + 0] = x;
    ctx->d->qpos[adr + 1] = y;
    ctx->d->qpos[adr + 2] = z;
    mj_forward(ctx->m, ctx->d);
    return 0;
}
