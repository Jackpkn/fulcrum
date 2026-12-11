/*
 * Offscreen MuJoCo scene synchronizer and shaded RGB pinhole raycaster (`mj_multiRay`).
 * Zero OpenGL/CGL window context required; renders live `obj_*` bodies and visual robot meshes.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>

#define VIEWER_MAX_JOINTS 16
#define VIEWER_MAX_OBJS 64

typedef struct {
    int32_t kind; /* 0 = free, 1 = slide, 2 = static */
    int32_t qpos_adr;
    double slide_min;
    double slide_max;
    double local_center[3];
    double rest_centroid[3];
    double world_axis[3];
    double sorted_extents[3];
    char label[32];
} ViewerObjDesc;

typedef struct {
    mjModel* m;
    mjData* d;
    int n_arm_qpos;
    int arm_qpos[VIEWER_MAX_JOINTS];
    int n_finger_qpos;
    int finger_qpos[VIEWER_MAX_JOINTS];
    int n_objs;
    ViewerObjDesc objs[VIEWER_MAX_OBJS];
} FulcrumMjViewer;

static void body_local_aabb(const mjModel* m, int body_id, double out_lc[3], double out_he[3]) {
    int gstart = m->body_geomadr[body_id];
    int gnum = m->body_geomnum[body_id];
    if (gstart < 0 || gnum <= 0) {
        memset(out_lc, 0, sizeof(double) * 3);
        out_he[0] = out_he[1] = out_he[2] = 0.02;
        return;
    }
    double bmin[3] = {1e9, 1e9, 1e9};
    double bmax[3] = {-1e9, -1e9, -1e9};
    for (int g = gstart; g < gstart + gnum; ++g) {
        const mjtNum* gp = m->geom_pos + 3 * g;
        const mjtNum* gs = m->geom_size + 3 * g;
        int gt = m->geom_type[g];
        double he[3];
        if (gt == mjGEOM_CYLINDER || gt == mjGEOM_CAPSULE) {
            double extra = (gt == mjGEOM_CAPSULE) ? (double)gs[0] : 0.0;
            he[0] = (double)gs[0];
            he[1] = (double)gs[0];
            he[2] = (double)gs[1] + extra;
        } else if (gt == mjGEOM_SPHERE) {
            he[0] = he[1] = he[2] = (double)gs[0];
        } else {
            he[0] = (double)gs[0];
            he[1] = (double)gs[1];
            he[2] = (double)gs[2];
        }
        for (int a = 0; a < 3; ++a) {
            if ((double)gp[a] - he[a] < bmin[a]) bmin[a] = (double)gp[a] - he[a];
            if ((double)gp[a] + he[a] > bmax[a]) bmax[a] = (double)gp[a] + he[a];
        }
    }
    for (int a = 0; a < 3; ++a) {
        out_lc[a] = 0.5 * (bmin[a] + bmax[a]);
        out_he[a] = 0.5 * (bmax[a] - bmin[a]);
    }
}

static void sort3(const double in[3], double out[3]) {
    out[0] = in[0];
    out[1] = in[1];
    out[2] = in[2];
    if (out[0] > out[1]) { double t = out[0]; out[0] = out[1]; out[1] = t; }
    if (out[1] > out[2]) { double t = out[1]; out[1] = out[2]; out[2] = t; }
    if (out[0] > out[1]) { double t = out[0]; out[0] = out[1]; out[1] = t; }
}

static void mat3_mul_vec3(const mjtNum* R, const double v[3], double out[3]) {
    out[0] = (double)R[0] * v[0] + (double)R[1] * v[1] + (double)R[2] * v[2];
    out[1] = (double)R[3] * v[0] + (double)R[4] * v[1] + (double)R[5] * v[2];
    out[2] = (double)R[6] * v[0] + (double)R[7] * v[1] + (double)R[8] * v[2];
}

FulcrumMjViewer* fulcrum_mj_viewer_load(const char* xml_path) {
    if (!xml_path) return NULL;
    char err[512] = {0};
    mjModel* m = mj_loadXML(xml_path, NULL, err, sizeof(err));
    if (!m) {
        fprintf(stderr, "[fulcrum-viewer] mj_loadXML failed: %s\n", err);
        return NULL;
    }
    mjData* d = mj_makeData(m);
    if (!d) {
        mj_deleteModel(m);
        return NULL;
    }
    mj_forward(m, d);

    FulcrumMjViewer* v = (FulcrumMjViewer*)calloc(1, sizeof(FulcrumMjViewer));
    if (!v) {
        mj_deleteData(d);
        mj_deleteModel(m);
        return NULL;
    }
    v->m = m;
    v->d = d;

    int dynamic_bodies[VIEWER_MAX_OBJS];
    int n_dyn = 0;

    for (int j = 0; j < m->njnt; ++j) {
        int jt = m->jnt_type[j];
        int adr = m->jnt_qposadr[j];
        int bid = m->jnt_bodyid[j];
        const char* jname = mj_id2name(m, mjOBJ_JOINT, j);
        if (!jname) jname = "";

        if (jt == mjJNT_HINGE) {
            if (v->n_arm_qpos < VIEWER_MAX_JOINTS) {
                v->arm_qpos[v->n_arm_qpos++] = adr;
            }
        } else if (jt == mjJNT_SLIDE && strstr(jname, "finger") != NULL) {
            if (v->n_finger_qpos < VIEWER_MAX_JOINTS) {
                v->finger_qpos[v->n_finger_qpos++] = adr;
            }
        } else if (jt == mjJNT_FREE && v->n_objs < VIEWER_MAX_OBJS) {
            const char* bname = mj_id2name(m, mjOBJ_BODY, bid);
            if (!bname || strncmp(bname, "obj_", 4) != 0) continue;
            ViewerObjDesc* od = &v->objs[v->n_objs++];
            od->kind = 0;
            od->qpos_adr = adr;
            double he[3];
            body_local_aabb(m, bid, od->local_center, he);
            sort3(he, od->sorted_extents);
            double off[3];
            mat3_mul_vec3(d->xmat + 9 * bid, od->local_center, off);
            for (int a = 0; a < 3; ++a) od->rest_centroid[a] = (double)d->xpos[3 * bid + a] + off[a];
            strncpy(od->label, bname + 4, 31);
            if (n_dyn < VIEWER_MAX_OBJS) dynamic_bodies[n_dyn++] = bid;
        } else if (jt == mjJNT_SLIDE && v->n_objs < VIEWER_MAX_OBJS) {
            int child_bid = -1;
            const char* child_lbl = NULL;
            for (int ob = 1; ob < m->nbody; ++ob) {
                const char* obname = mj_id2name(m, mjOBJ_BODY, ob);
                if (!obname || strncmp(obname, "obj_", 4) != 0) continue;
                int cur = ob;
                while (cur > 0) {
                    if (cur == bid) {
                        child_bid = ob;
                        child_lbl = obname + 4;
                        break;
                    }
                    cur = m->body_parentid[cur];
                }
                if (child_bid >= 0) break;
            }
            if (child_bid < 0 || !child_lbl) continue;

            ViewerObjDesc* od = &v->objs[v->n_objs++];
            od->kind = 1;
            od->qpos_adr = adr;
            double smin = (double)m->jnt_range[2 * j + 0];
            double smax = (double)m->jnt_range[2 * j + 1];
            if (smax <= smin) { smin = -0.35; smax = 0.35; }
            od->slide_min = smin;
            od->slide_max = smax;
            double he[3];
            body_local_aabb(m, child_bid, od->local_center, he);
            sort3(he, od->sorted_extents);
            double off[3];
            mat3_mul_vec3(d->xmat + 9 * child_bid, od->local_center, off);
            for (int a = 0; a < 3; ++a) od->rest_centroid[a] = (double)d->xpos[3 * child_bid + a] + off[a];
            double ax_in[3] = {(double)m->jnt_axis[3 * j], (double)m->jnt_axis[3 * j + 1], (double)m->jnt_axis[3 * j + 2]};
            mat3_mul_vec3(d->xmat + 9 * bid, ax_in, od->world_axis);
            double an = sqrt(od->world_axis[0]*od->world_axis[0] + od->world_axis[1]*od->world_axis[1] + od->world_axis[2]*od->world_axis[2]);
            if (an > 1e-9) {
                for (int a = 0; a < 3; ++a) od->world_axis[a] /= an;
            }
            strncpy(od->label, child_lbl, 31);
            if (n_dyn < VIEWER_MAX_OBJS) dynamic_bodies[n_dyn++] = child_bid;
        }
    }

    for (int ob = 1; ob < m->nbody && v->n_objs < VIEWER_MAX_OBJS; ++ob) {
        const char* obname = mj_id2name(m, mjOBJ_BODY, ob);
        if (!obname || strncmp(obname, "obj_", 4) != 0) continue;
        int is_dyn = 0;
        for (int k = 0; k < n_dyn; ++k) {
            if (dynamic_bodies[k] == ob) { is_dyn = 1; break; }
        }
        if (is_dyn) continue;
        ViewerObjDesc* od = &v->objs[v->n_objs++];
        od->kind = 2;
        od->qpos_adr = -1;
        double he[3];
        body_local_aabb(m, ob, od->local_center, he);
        sort3(he, od->sorted_extents);
        double off[3];
        mat3_mul_vec3(d->xmat + 9 * ob, od->local_center, off);
        for (int a = 0; a < 3; ++a) od->rest_centroid[a] = (double)d->xpos[3 * ob + a] + off[a];
        strncpy(od->label, obname + 4, 31);
    }

    return v;
}

void fulcrum_mj_viewer_free(FulcrumMjViewer* v) {
    if (!v) return;
    if (v->d) mj_deleteData(v->d);
    if (v->m) mj_deleteModel(v->m);
    free(v);
}

int fulcrum_mj_viewer_obj_count(const FulcrumMjViewer* v) {
    return v ? v->n_objs : 0;
}

int fulcrum_mj_viewer_get_obj(const FulcrumMjViewer* v, int idx, ViewerObjDesc* out) {
    if (!v || !out || idx < 0 || idx >= v->n_objs) return -1;
    *out = v->objs[idx];
    return 0;
}

int fulcrum_mj_viewer_arm_dof(const FulcrumMjViewer* v) {
    return v ? v->n_arm_qpos : 0;
}

void fulcrum_mj_viewer_begin_sync(FulcrumMjViewer* v, const float* q, int q_len, double jaw_width_m) {
    if (!v) return;
    for (int i = 0; i < v->n_arm_qpos && i < q_len; ++i) {
        v->d->qpos[v->arm_qpos[i]] = (double)q[i];
    }
    double hw = 0.5 * jaw_width_m;
    if (hw < 0.0) hw = 0.0;
    if (hw > 0.04) hw = 0.04;
    for (int i = 0; i < v->n_finger_qpos; ++i) {
        v->d->qpos[v->finger_qpos[i]] = hw;
    }
}

void fulcrum_mj_viewer_set_qpos1(FulcrumMjViewer* v, int qpos_adr, double val) {
    if (!v || qpos_adr < 0 || qpos_adr >= v->m->nq) return;
    v->d->qpos[qpos_adr] = val;
}

void fulcrum_mj_viewer_set_free(FulcrumMjViewer* v, int qpos_adr, const double pos[3], const double quat[4]) {
    if (!v || qpos_adr < 0 || qpos_adr + 7 > v->m->nq) return;
    for (int a = 0; a < 3; ++a) v->d->qpos[qpos_adr + a] = pos[a];
    for (int a = 0; a < 4; ++a) v->d->qpos[qpos_adr + 3 + a] = quat[a];
}

void fulcrum_mj_viewer_forward(FulcrumMjViewer* v) {
    if (!v) return;
    mj_kinematics(v->m, v->d);
    mj_camlight(v->m, v->d);
}

static uint8_t clamp_u8(double x) {
    if (x <= 0.0) return 0;
    if (x >= 255.0) return 255;
    return (uint8_t)(x + 0.5);
}

int fulcrum_mj_viewer_render_rgb(
    FulcrumMjViewer* v,
    const char* cam_name,
    int width,
    int height,
    uint8_t* out_rgb,
    double out_cam_pos[3],
    double out_cam_mat[9],
    double* out_fovy_deg
) {
    if (!v || !out_rgb || width <= 0 || height <= 0) return -1;
    int cid = cam_name ? mj_name2id(v->m, mjOBJ_CAMERA, cam_name) : -1;
    if (cid < 0) cid = mj_name2id(v->m, mjOBJ_CAMERA, "overhead_cam");
    if (cid < 0 && v->m->ncam > 0) cid = 0;
    if (cid < 0) return -2;

    const mjtNum* cpos = v->d->cam_xpos + 3 * cid;
    const mjtNum* cmat = v->d->cam_xmat + 9 * cid;
    const double fovy_deg = (double)v->m->cam_fovy[cid];
    const double fy = 0.5 * (double)height / tan(0.5 * fovy_deg * (M_PI / 180.0));
    const double fx = fy;
    const double cx = 0.5 * (double)width;
    const double cy = 0.5 * (double)height;

    const int nray = width * height;
    mjtNum* vecs = (mjtNum*)malloc((size_t)(3 * nray) * sizeof(mjtNum));
    mjtNum* dists = (mjtNum*)malloc((size_t)nray * sizeof(mjtNum));
    mjtNum* normals = (mjtNum*)malloc((size_t)(3 * nray) * sizeof(mjtNum));
    int* geomids = (int*)malloc((size_t)nray * sizeof(int));
    if (!vecs || !dists || !normals || !geomids) {
        free(vecs); free(dists); free(normals); free(geomids);
        return -3;
    }

    for (int py = 0; py < height; ++py) {
        const double ry = -((double)py - cy) / fy;
        for (int px = 0; px < width; ++px) {
            const int idx = py * width + px;
            const double rx = ((double)px - cx) / fx;
            const double rz = -1.0;
            const double inv_n = 1.0 / sqrt(rx * rx + ry * ry + 1.0);
            const double dx = rx * inv_n;
            const double dy = ry * inv_n;
            const double dz = rz * inv_n;
            vecs[3 * idx + 0] = cmat[0] * dx + cmat[1] * dy + cmat[2] * dz;
            vecs[3 * idx + 1] = cmat[3] * dx + cmat[4] * dy + cmat[5] * dz;
            vecs[3 * idx + 2] = cmat[6] * dx + cmat[7] * dy + cmat[8] * dz;
        }
    }

    /* Render visible groups (0, 1, 2); omit group 3 collision proxies. */
    const mjtByte geomgroup[6] = {1, 1, 1, 0, 0, 0};
    mj_multiRay(v->m, v->d, cpos, vecs, geomgroup, 1, -1, geomids, dists, normals, nray, 3.5);

    const double lx = 0.36, ly = 0.28, lz = 0.89;
    for (int i = 0; i < nray; ++i) {
        const int gid = geomids[i];
        const double d = (double)dists[i];
        if (gid < 0 || d <= 0.02) {
            out_rgb[3 * i + 0] = 28;
            out_rgb[3 * i + 1] = 34;
            out_rgb[3 * i + 2] = 44;
            continue;
        }
        const int matid = v->m->geom_matid[gid];
        const float* rgba = (matid >= 0) ? (v->m->mat_rgba + 4 * matid) : (v->m->geom_rgba + 4 * gid);
        double cr = (double)rgba[0], cg = (double)rgba[1], cb = (double)rgba[2];

        /* Subtle spatial grid on floor/plane geoms for depth perception. */
        if (v->m->geom_type[gid] == mjGEOM_PLANE) {
            double hx = (double)cpos[0] + d * (double)vecs[3 * i + 0];
            double hy = (double)cpos[1] + d * (double)vecs[3 * i + 1];
            int gx = (int)floor(hx * 10.0) & 1;
            int gy = (int)floor(hy * 10.0) & 1;
            double tint = (gx ^ gy) ? 0.92 : 1.04;
            cr *= tint; cg *= tint; cb *= tint;
        }

        double nx = (double)normals[3 * i + 0];
        double ny = (double)normals[3 * i + 1];
        double nz = (double)normals[3 * i + 2];
        double ndl = fabs(nx * lx + ny * ly + nz * lz);
        double view_dot = fabs(nx * (double)vecs[3 * i + 0] + ny * (double)vecs[3 * i + 1] + nz * (double)vecs[3 * i + 2]);
        double shade = 0.42 + 0.48 * ndl + 0.12 * view_dot;

        out_rgb[3 * i + 0] = clamp_u8(cr * shade * 255.0);
        out_rgb[3 * i + 1] = clamp_u8(cg * shade * 255.0);
        out_rgb[3 * i + 2] = clamp_u8(cb * shade * 255.0);
    }

    free(vecs); free(dists); free(normals); free(geomids);

    if (out_cam_pos) {
        for (int a = 0; a < 3; ++a) out_cam_pos[a] = (double)cpos[a];
    }
    if (out_cam_mat) {
        for (int a = 0; a < 9; ++a) out_cam_mat[a] = (double)cmat[a];
    }
    if (out_fovy_deg) *out_fovy_deg = fovy_deg;
    return 0;
}
