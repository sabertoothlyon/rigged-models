#!/usr/bin/env python3
"""Auto-rig the static Grab3D models in the rigged-models library.

Forward = +Z, up = +Y for every creature (verified from geometry slices:
head/frill/fluke positions). Skeletons are placed from per-body-plan
proportions measured against each mesh's bounds; weights are inverse
segment-distance inside region masks, Laplacian-smoothed over mesh
adjacency with UV-seam welds, top-4 per vertex. Clips are procedural.

Props get functional bone rigs (ship bob/roll + mast sway, chest lid,
helm spin, cannon recoil, palm/coral sway, map curl...) with rigid
weights for separate part meshes (lid/helm/pennant/rudder/capstan).
"""
import json, struct, math, os, sys, hashlib
import numpy as np
from scipy import sparse

REPO = os.path.expanduser("~/workspace/rigged-models-work/repo")
BACKUP = os.path.expanduser("~/workspace/rigged-models-work/static-backup")

# ---------------- GLB io ----------------
def load_glb(path):
    d = open(path, "rb").read()
    ln = struct.unpack("<I", d[12:16])[0]
    j = json.loads(d[20:20+ln])
    off = 20 + ln
    bln = struct.unpack("<I", d[off:off+4])[0]
    return j, bytearray(d[off+8:off+8+bln])

def save_glb(path, j, binbuf):
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    bb = bytes(binbuf) + b"\0" * ((4 - len(binbuf) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bb)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(bb), 0x004E4942)); f.write(bb)

DT = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1", 5120: "i1", 5122: "<i2"}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
def read_acc(j, b, i):
    a = j["accessors"][i]; bv = j["bufferViews"][a["bufferView"]]
    dt = DT[a["componentType"]]; n = NC[a["type"]]
    es = np.dtype(dt).itemsize * n
    stride = bv.get("byteStride", es)
    base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    if stride != es:
        raw = np.frombuffer(bytes(b), dtype="u1", count=stride*a["count"],
                            offset=base).reshape(a["count"], stride)
        return raw[:, :es].copy().view(dt).reshape(a["count"], n)
    x = np.frombuffer(bytes(b), dtype=dt, count=a["count"]*n, offset=base)
    return x.reshape(a["count"], n) if n > 1 else x

# ---------------- math ----------------
def q_axis(axis, deg):
    a = np.array(axis, float); a /= (np.linalg.norm(a) or 1)
    h = math.radians(deg) / 2; s = math.sin(h)
    return (a[0]*s, a[1]*s, a[2]*s, math.cos(h))
def q_mul(a, b):
    x1,y1,z1,w1 = a; x2,y2,z2,w2 = b
    return (w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2,
            w1*z2+x1*y2-y1*x2+z1*w2, w1*w2-x1*x2-y1*y2-z1*z2)
AX = {"x": (1,0,0), "y": (0,1,0), "z": (0,0,1)}
def compose(specs):
    q = (0,0,0,1)
    for axis, deg in specs:
        q = q_mul(q, q_axis(AX[axis] if isinstance(axis, str) else axis, deg))
    return q

class Ctx:
    def __init__(self, mn, mx):
        self.mn, self.mx = mn, mx
        self.size = mx - mn
        self.c = (mn + mx) / 2
    def P(self, fx, fy, fz):
        """fx: -1..1 across width, fy: 0..1 height, fz: 0..1 tail->head."""
        return np.array([self.c[0] + fx*self.size[0]/2,
                         self.mn[1] + fy*self.size[1],
                         self.mn[2] + fz*self.size[2]])
    def norm(self, p):
        u = (p - self.mn) / np.maximum(self.size, 1e-9)
        xn = (p[:, 0] - self.c[0]) / max(self.size[0]/2, 1e-9)
        return u, xn

class Rig:
    def __init__(self, ctx):
        self.ctx = ctx; self.bones = []  # name,parent,pos,end
    def add(self, name, parent, pos, end=None):
        self.bones.append((name, parent, np.array(pos, float),
                           np.array(end if end is not None else pos, float)))
        return name
    def names(self): return [b[0] for b in self.bones]

def seg_dist(p, a, b):
    ab = b - a; L2 = ab @ ab
    if L2 < 1e-12: return np.linalg.norm(p - a, axis=1)
    t = np.clip(((p - a) @ ab) / L2, 0, 1)
    return np.linalg.norm(p - (a + np.outer(t, ab)), axis=1)

def compute_weights(pos, tris, rig, allowed, rigid=None):
    """allowed: bool (N,B). rigid: bone index for 100% or None."""
    B = len(rig.bones); N = len(pos)
    if rigid is not None:
        W = np.zeros((N, B)); W[:, rigid] = 1.0
    else:
        diag = np.linalg.norm(pos.max(0) - pos.min(0)) or 1
        eps = (0.035 * diag) ** 2
        W = np.zeros((N, B))
        for i, (_, _, a, b) in enumerate(rig.bones):
            W[:, i] = 1.0 / (seg_dist(pos, a, b) ** 2 + eps)
        W *= allowed
        s = W.sum(1, keepdims=True); s[s == 0] = 1; W /= s
        # adjacency smoothing (masked, seam-welded)
        if tris is not None and len(tris):
            e = np.vstack([tris[:, [0,1]], tris[:, [1,2]], tris[:, [2,0]]])
            e = np.unique(np.sort(e, axis=1), axis=0)
            A = sparse.csr_matrix((np.ones(len(e)*2),
                                   (np.r_[e[:,0], e[:,1]], np.r_[e[:,1], e[:,0]])),
                                  shape=(N, N))
            deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
            An = sparse.diags(1.0/deg) @ A
            # weld duplicate positions (UV seams)
            key = np.round(pos / (diag*1e-4)).astype(np.int64)
            _, rep = np.unique(key, axis=0, return_inverse=True)
            for _ in range(10):
                W = 0.55*W + 0.45*(An @ W)
                W *= allowed
                # weld average
                cnt = np.bincount(rep).astype(float)
                sums = np.zeros((len(cnt), W.shape[1])); np.add.at(sums, rep, W)
                W = (sums / cnt[:, None])[rep]
                W *= allowed
                s = W.sum(1, keepdims=True); s[s == 0] = 1; W /= s
    top = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, top, 1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    if top.shape[1] < 4:  # rigs with <4 bones still need VEC4 attributes
        pad = 4 - top.shape[1]
        top = np.hstack([top, np.zeros((len(top), pad), top.dtype)])
        w = np.hstack([w, np.zeros((len(w), pad), w.dtype)])
    return top.astype(np.uint16), w.astype(np.float32)

def allowed_from(rig, cand_sets):
    idx = {n: i for i, n in enumerate(rig.names())}
    A = np.zeros((len(cand_sets), len(rig.bones)), bool)
    for i, s in enumerate(cand_sets):
        for n in s:
            if n in idx: A[i, idx[n]] = True
    A[~A.any(1), 0] = True
    return A

# ---------------- pose helpers ----------------
def S(ph, a=1.0, off=0.0): return a * math.sin(ph + off)

# ---------------- templates ----------------
# Each returns (rig, mask_fn, clips, rigid_map)
# mask_fn(pos, node_name) -> allowed bool matrix ; rigid_map node_name->bone
# clips: [(name, duration, frames, pose_fn)] pose_fn(t)->(rot, offset_frac, scales)

def biped(slug, ctx, prm):
    r = Rig(ctx); P = ctx.P
    hipu, hipy = prm["hip"]; chu, chy = prm["chest"]; nku, nky = prm["neck"]
    hdu, hdy = prm["head"]; legx = prm.get("legx", .5); armx = prm.get("armx", .35)
    r.add("root", None, P(0, hipy, hipu), P(0, hipy+.05, hipu+.12))
    r.add("spine", "root", P(0, (hipy+chy)/2, (hipu+chu)/2), P(0, chy, chu))
    r.add("chest", "spine", P(0, chy, chu), P(0, nky, nku))
    r.add("neck", "chest", P(0, nky, nku), P(0, hdy, hdu))
    r.add("head", "neck", P(0, hdy, hdu), P(0, hdy-.03, .995))
    r.add("jaw", "head", P(0, hdy-.09, hdu), P(0, hdy-.13, .98))
    tail_y = prm.get("taily", hipy+.08)
    prev, pu = "root", hipu
    for i, f in enumerate([.72, .45, .22, .02]):
        u = hipu * f
        r.add(f"tail{i+1}", prev, P(0, hipy+(tail_y-hipy)*(1-f), u),
              P(0, tail_y, max(hipu*(f-.25), 0)))
        prev = f"tail{i+1}"
    for s, sx in (("L", -1), ("R", 1)):
        r.add(f"thigh.{s}", "root", P(sx*legx, hipy-.04, hipu), P(sx*legx, hipy*.55, hipu+.05))
        r.add(f"shin.{s}", f"thigh.{s}", P(sx*legx, hipy*.55, hipu+.05), P(sx*legx, .10, hipu-.02))
        r.add(f"foot.{s}", f"shin.{s}", P(sx*legx, .10, hipu-.02), P(sx*legx, .02, hipu+.09))
        r.add(f"toe.{s}", f"foot.{s}", P(sx*legx, .02, hipu+.09), P(sx*legx, .01, hipu+.16))
        r.add(f"upperarm.{s}", "chest", P(sx*armx, chy-.08, chu+.02), P(sx*(armx+.12), chy-.28, chu+.05))
        r.add(f"forearm.{s}", f"upperarm.{s}", P(sx*(armx+.12), chy-.28, chu+.05), P(sx*armx, chy-.42, chu+.10))
        r.add(f"hand.{s}", f"forearm.{s}", P(sx*armx, chy-.42, chu+.10), P(sx*armx, chy-.52, chu+.14))
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        for i in range(len(pos)):
            s = "L" if xn[i] < 0 else "R"; uu, yy = u[i,2], u[i,1]
            if uu > nku: c = {"neck", "head"} | ({"jaw"} if yy < hdy-.04 else set())
            elif uu < hipu-.05 and yy > .22: c = {"tail1","tail2","tail3","tail4","root"}
            elif yy < hipy and abs(uu-hipu) < .20 and abs(xn[i]) > .16:
                c = {f"thigh.{s}", f"shin.{s}", f"foot.{s}", f"toe.{s}", "root"}
            elif yy < chy and uu > chu-.06 and abs(xn[i]) > .14:
                c = {f"upperarm.{s}", f"forearm.{s}", f"hand.{s}", "chest"}
            else: c = {"root","spine","chest","neck","tail1","thigh.L","thigh.R","upperarm.L","upperarm.R"}
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}
            if kind == "idle":
                R["chest"] = [("x", S(ph, 1.6))]; R["neck"] = [("x", S(ph, -1.2))]
                R["head"] = [("y", S(ph*.5, 7, .6)), ("x", S(ph*2, 1.5))]
                R["jaw"] = [("x", 2.5 + 2*max(0, math.sin(ph*.5-1.2)))]
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 4.5, -i*.55)), ("x", S(ph*2, 1.2, -i))]
                for s in "LR":
                    R[f"upperarm.{s}"] = [("x", S(ph, 3))]
                    R[f"thigh.{s}"] = [("x", S(ph, 1.0, 0 if s=="L" else math.pi))]
                return R, (0, .006*math.sin(ph), 0), {}
            if kind == "roar":
                k = math.sin(ph)**2  # swell
                R["root"] = [("x", -6*k)]; R["spine"] = [("x", -5*k)]
                R["chest"] = [("x", -6*k)]; R["neck"] = [("x", -14*k)]
                R["head"] = [("x", -10*k), ("y", S(ph, 4))]
                R["jaw"] = [("x", 38*k + 3)]
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 6, -i*.5)), ("x", -3*k)]
                for s in "LR":
                    R[f"upperarm.{s}"] = [("x", -22*k), ("z", (14 if s=="L" else -14)*k)]
                    R[f"forearm.{s}"] = [("x", -18*k)]
                    R[f"thigh.{s}"] = [("x", 4*k)]
                return R, (0, .01*k, 0), {}
            if kind == "sniff":
                k = .5 + .5*math.sin(ph)
                R["spine"] = [("x", 7*k)]; R["chest"] = [("x", 8*k)]
                R["neck"] = [("x", 16*k)]; R["head"] = [("x", 12*k), ("y", S(ph*2, 6))]
                R["jaw"] = [("x", 4 + 5*max(0, math.sin(ph*3)))]
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 5, -i*.55))]
                for s2 in "LR": R[f"upperarm.{s2}"] = [("x", S(ph, 4))]
                return R, (0, -.012*k, .01*k), {}
            run = kind == "run"; amp = 40 if run else 25
            R["root"] = [("x", (-6 if run else -2) + S(ph*2, 2.2)), ("z", S(ph, 3.2))]
            R["spine"] = [("y", S(ph, 4))]; R["chest"] = [("y", S(ph, -5)), ("x", S(ph*2, 1.8, .5))]
            R["neck"] = [("x", S(ph*2, 2.5, 1))]; R["head"] = [("y", S(ph, 3, .4)), ("x", S(ph*2, -2, 1.2))]
            R["jaw"] = [("x", (8 if run else 3) + 2.5*max(0, math.sin(ph*2)))]
            for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 7 if run else 5, -.5-i*.5)), ("x", S(ph*2, 3 if run else 2, -i*.7))]
            for s, off in (("L", 0), ("R", math.pi)):
                p = ph + off; flex = max(0, math.sin(p+2.2))**1.4
                R[f"thigh.{s}"] = [("x", -amp*math.sin(p))]
                R[f"shin.{s}"] = [("x", (55 if run else 38)*flex + 6)]
                R[f"foot.{s}"] = [("x", -(38 if run else 24)*flex + 10*math.sin(p-.7))]
                R[f"toe.{s}"] = [("x", 14*max(0, math.sin(p-2.4)))]
                R[f"upperarm.{s}"] = [("x", (12 if run else 8)*math.sin(p))]
                R[f"forearm.{s}"] = [("x", -5 - 4*max(0, -math.sin(p)))]
            return R, (0, (.028 if run else .015)*math.sin(ph*2+.6), 0), {}
        return f
    clips = [("idle", 2.4, 33, pose("idle")), ("walk", 1.1, 25, pose("walk")),
             ("run", .65, 25, pose("run")), ("sniff", 2.2, 33, pose("sniff")),
             ("roar", 2.0, 33, pose("roar"))]
    return r, mask, clips, {}

def quadruped(slug, ctx, prm):
    r = Rig(ctx); P = ctx.P
    ru, ry = prm["rear"]; fu, fy = prm["front"]
    neck_pts = prm["neck"]  # list of (u,y) base..head-base
    hdu, hdy = prm["head"]; legx = prm.get("legx", .55)
    r.add("root", None, P(0, ry, ru), P(0, (ry+fy)/2, (ru+fu)/2))
    r.add("spine", "root", P(0, (ry+fy)/2+.02, (ru+fu)/2), P(0, fy, fu))
    r.add("chest", "spine", P(0, fy, fu), P(0, neck_pts[0][1], neck_pts[0][0]))
    prev = "chest"
    for i, (uu, yy) in enumerate(neck_pts):
        nxt = neck_pts[i+1] if i+1 < len(neck_pts) else (hdu, hdy)
        r.add(f"neck{i+1}", prev, P(0, yy, uu), P(0, nxt[1], nxt[0])); prev = f"neck{i+1}"
    r.add("head", prev, P(0, hdy, hdu), P(0, hdy-.04, .995))
    r.add("jaw", "head", P(0, hdy-.08, hdu), P(0, hdy-.12, .98))
    tail_y = prm.get("taily", ry-.12); prev = "root"
    for i, f in enumerate([.7, .42, .18, .02]):
        u = ru*f
        r.add(f"tail{i+1}", prev, P(0, ry+(tail_y-ry)*(1-f), u), P(0, tail_y, max(ru*(f-.25), 0)))
        prev = f"tail{i+1}"
    for tag, uu, yy, par in (("rear", ru, ry, "root"), ("front", fu, fy, "chest")):
        for s, sx in (("L", -1), ("R", 1)):
            r.add(f"{tag}Upper.{s}", par, P(sx*legx, yy-.03, uu), P(sx*legx, yy*.52, uu+.015))
            r.add(f"{tag}Lower.{s}", f"{tag}Upper.{s}", P(sx*legx, yy*.52, uu+.015), P(sx*legx, .09, uu-.01))
            r.add(f"{tag}Foot.{s}", f"{tag}Lower.{s}", P(sx*legx, .09, uu-.01), P(sx*legx, .015, uu+.06))
    nneck = len(neck_pts)
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        for i in range(len(pos)):
            s = "L" if xn[i] < 0 else "R"; uu, yy = u[i,2], u[i,1]
            if uu > neck_pts[-1][0]: c = {f"neck{nneck}", "head"} | ({"jaw"} if yy < hdy-.03 else set())
            elif uu > fu+.02 and yy > fy-.05: c = {"chest"} | {f"neck{k+1}" for k in range(nneck)} | {"head"}
            elif uu < ru-.06 and yy > .13: c = {"tail1","tail2","tail3","tail4","root"}
            elif yy < max(ry, fy) and abs(xn[i]) > .18 and (abs(uu-ru) < .15 or abs(uu-fu) < .15):
                tag = "rear" if abs(uu-ru) <= abs(uu-fu) else "front"
                c = {f"{tag}Upper.{s}", f"{tag}Lower.{s}", f"{tag}Foot.{s}", "root" if tag=="rear" else "chest"}
            else: c = {"root","spine","chest","tail1"} | {f"neck{k+1}" for k in range(nneck)}
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}
            if kind == "idle":
                R["chest"] = [("x", S(ph, 1.2))]
                for k in range(nneck): R[f"neck{k+1}"] = [("x", S(ph, 1.5, -k*.4)), ("y", S(ph*.5, 2.5, -k*.3))]
                R["head"] = [("y", S(ph*.5, 6, .5)), ("x", S(ph, 2))]
                R["jaw"] = [("x", 3 + 3*max(0, math.sin(ph*2)))]  # chewing
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 5, -i*.55))]
                return R, (0, .004*math.sin(ph), 0), {}
            if kind == "roar":
                k = math.sin(ph)**2
                R["chest"] = [("x", -4*k)]
                for kk in range(nneck): R[f"neck{kk+1}"] = [("x", -9*k)]
                R["head"] = [("x", -8*k)]; R["jaw"] = [("x", 30*k+3)]
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 6, -i*.5))]
                return R, (0, .008*k, 0), {}
            if kind == "sniff":
                k = .5 + .5*math.sin(ph)
                R["chest"] = [("x", 5*k)]
                for kk in range(nneck): R[f"neck{kk+1}"] = [("x", 13*k), ("y", S(ph*2, 3, -kk))]
                R["head"] = [("x", 10*k), ("y", S(ph*2, 5))]
                R["jaw"] = [("x", 4 + 5*max(0, math.sin(ph*3)))]
                for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 5, -i*.55))]
                return R, (0, -.01*k, .008*k), {}
            run = kind == "run"; amp = 30 if run else 18
            R["root"] = [("x", S(ph*2, 2.4 if run else 1.2)), ("z", S(ph, 2.2))]
            R["spine"] = [("y", S(ph, 3))]; R["chest"] = [("y", S(ph, -3)), ("x", S(ph*2, 1.6, .6))]
            for k in range(nneck): R[f"neck{k+1}"] = [("x", S(ph*2, 2.2, 1-k*.4))]
            R["head"] = [("x", S(ph*2, -2, 1.4))]; R["jaw"] = [("x", 4 + 2*max(0, math.sin(ph*2)))]
            for i in range(4): R[f"tail{i+1}"] = [("y", S(ph, 6 if run else 4.5, -.5-i*.5)), ("x", S(ph*2, 2, -i*.6))]
            # diagonal walk: FL+RR together; run: front pair / rear pair
            offs = {("front","L"): 0, ("rear","R"): 0, ("front","R"): math.pi, ("rear","L"): math.pi} if not run else \
                   {("front","L"): 0, ("front","R"): .5, ("rear","L"): math.pi, ("rear","R"): math.pi+.5}
            for (tag, s), off in offs.items():
                p = ph + off; flex = max(0, math.sin(p+2.2))**1.4
                R[f"{tag}Upper.{s}"] = [("x", -amp*math.sin(p))]
                R[f"{tag}Lower.{s}"] = [("x", (42 if run else 26)*flex + 4)]
                R[f"{tag}Foot.{s}"] = [("x", -(28 if run else 16)*flex + 8*math.sin(p-.7))]
            return R, (0, (.022 if run else .010)*math.sin(ph*2+.6), 0), {}
        return f
    clips = [("idle", 2.6, 33, pose("idle")), ("walk", 1.4, 25, pose("walk")),
             ("run", .8, 25, pose("run")), ("sniff", 2.4, 33, pose("sniff")),
             ("roar", 2.0, 33, pose("roar"))]
    return r, mask, clips, {}

def swimmer(slug, ctx, prm):
    """Fish/mammal/turtle/seal/plesiosaur: spine chain + tail + paired fins."""
    r = Rig(ctx); P = ctx.P
    cy = prm.get("cy", .5); rootu = prm.get("rootu", .5)
    neck_pts = prm.get("neck", [( .82, cy+.02)])
    hdu, hdy = prm.get("head", (.92, cy+.02))
    r.add("root", None, P(0, cy, rootu), P(0, cy, rootu+.14))
    r.add("spine", "root", P(0, cy, rootu+.14), P(0, cy+.01, rootu+.28))
    r.add("chest", "spine", P(0, cy+.01, rootu+.28), P(0, neck_pts[0][1], neck_pts[0][0]))
    prev = "chest"
    for i, (uu, yy) in enumerate(neck_pts):
        nxt = neck_pts[i+1] if i+1 < len(neck_pts) else (hdu, hdy)
        r.add(f"neck{i+1}", prev, P(0, yy, uu), P(0, nxt[1], nxt[0])); prev = f"neck{i+1}"
    r.add("head", prev, P(0, hdy, hdu), P(0, hdy-.02, .995))
    r.add("jaw", "head", P(0, hdy-.10, hdu), P(0, hdy-.13, .98))
    prev = "root"; tail_us = prm.get("tail", [.36, .22, .10, .01])
    for i, uu in enumerate(tail_us):
        nxt = tail_us[i+1] if i+1 < len(tail_us) else 0
        r.add(f"tail{i+1}", prev, P(0, cy, uu), P(0, cy, nxt)); prev = f"tail{i+1}"
    fins = prm.get("fins", [])  # (tag, u, y, tipx, tipy, tipu, parent)
    for tag, uu, yy, tx, ty, tu, par in fins:
        for s, sx in (("L", -1), ("R", 1)):
            r.add(f"{tag}.{s}", par, P(sx*.35, yy, uu), P(sx*tx, ty, tu))
            r.add(f"{tag}Tip.{s}", f"{tag}.{s}", P(sx*tx, ty, tu), P(sx*min(tx+.25, 1.05), ty-.04, tu-.06))
    nneck = len(neck_pts); lateral = prm.get("lateral", False)
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        for i in range(len(pos)):
            s = "L" if xn[i] < 0 else "R"; uu, yy = u[i,2], u[i,1]
            fin_c = set()
            for tag, fu2, fy2, tx, ty, tu, par in fins:
                if abs(xn[i]) > .42 and abs(uu-fu2) < .20 and yy < cy+.18:
                    fin_c |= {f"{tag}.{s}", f"{tag}Tip.{s}", par}
            if uu > neck_pts[-1][0]: c = {f"neck{nneck}", "head"} | ({"jaw"} if yy < hdy-.04 else set())
            elif fin_c and abs(xn[i]) > .55: c = fin_c
            elif uu < rootu-.04 and abs(xn[i]) < .62: c = {"tail1","tail2","tail3","tail4","root"}
            elif uu < rootu-.04: c = {"tail1","tail2","tail3","tail4","root"} | fin_c
            else: c = {"root","spine","chest"} | {f"neck{k+1}" for k in range(nneck)} | fin_c
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}; ax = "y" if lateral else "x"
            if kind == "idle":
                R["spine"] = [(ax, S(ph, 2))]; R["chest"] = [(ax, S(ph, -2, .5))]
                R["head"] = [("y", S(ph*.5, 4))]
                for i in range(len(tail_us)): R[f"tail{i+1}"] = [(ax, S(ph, 3.5, -.6-i*.6))]
                for tag, *_ in fins:
                    for s in "LR": R[f"{tag}.{s}"] = [("z", (1 if s=="L" else -1)*S(ph, 6, .3))]
                return R, (0, .01*math.sin(ph), 0), {}
            fast = kind == "swim-fast"; amp = 13 if fast else 8
            R["root"] = [(ax, S(ph, amp*.45)), ("z", S(ph, 2 if not lateral else 3))]
            R["spine"] = [(ax, S(ph, amp*.6, -.5))]; R["chest"] = [(ax, S(ph, amp*.55, -1.0))]
            for k in range(nneck): R[f"neck{k+1}"] = [(ax, S(ph, amp*.4, -1.4-k*.4))]
            R["head"] = [(ax, S(ph, amp*.35, -1.8))]; R["jaw"] = [("x", 5 + 4*max(0, math.sin(ph)))]
            for i in range(len(tail_us)): R[f"tail{i+1}"] = [(ax, S(ph, amp, -1.2-i*.65))]
            for tag, *_ in fins:
                for s in "LR":
                    R[f"{tag}.{s}"] = [("z", (1 if s=="L" else -1)*S(ph, 16 if fast else 11, .4)),
                                       ("x", S(ph, 6, .9))]
                    R[f"{tag}Tip.{s}"] = [("z", (1 if s=="L" else -1)*S(ph, 12, -.3))]
            return R, (0, (.03 if fast else .018)*math.sin(ph+.7), 0), {}
        return f
    def sniff(t):
        ph = 2*math.pi*t; k = .5 + .5*math.sin(ph); R = {}
        R["chest"] = [("x", 6*k)]
        for kk in range(nneck): R[f"neck{kk+1}"] = [("x", 10*k), ("y", S(ph*2, 5, -kk))]
        R["head"] = [("x", 8*k), ("y", S(ph*2, 7))]
        R["jaw"] = [("x", 5 + 7*max(0, math.sin(ph*3)))]
        for i in range(len(tail_us)): R[f"tail{i+1}"] = [("y" if lateral else "x", S(ph, 4, -.6-i*.6))]
        for tag, *_ in fins:
            for s2 in "LR": R[f"{tag}.{s2}"] = [("z", (1 if s2=="L" else -1)*S(ph, 7, .3))]
        return R, (0, -.015*k, .01*k), {}
    clips = [("idle", 2.6, 33, pose("idle")), ("walk", 1.6, 25, pose("swim")),
             ("run", 1.0, 25, pose("swim-fast")), ("sniff", 2.2, 33, sniff),
             ("swim", 1.6, 25, pose("swim")), ("swim-fast", 1.0, 25, pose("swim-fast"))]
    if prm.get("roar"):
        base = pose("idle")
        def roar(t, base=base):
            R, off, sc = base(t); k = math.sin(2*math.pi*t)**2
            R["neck1"] = [("x", -12*k)]; R["head"] = [("x", -10*k)]; R["jaw"] = [("x", 34*k+3)]
            return R, (0, .02*k, 0), sc
        clips.append(("roar", 2.0, 33, roar))
    return r, mask, clips, {}

def winged(slug, ctx, prm):
    """Parrot / pterodactyl."""
    r = Rig(ctx); P = ctx.P
    r.add("root", None, P(0, prm["body"][1], prm["body"][0]), P(0, prm["body"][1]+.12, prm["body"][0]+.14))
    r.add("spine", "root", P(0, prm["body"][1]+.12, prm["body"][0]+.14), P(0, prm["neck"][1], prm["neck"][0]))
    r.add("neck", "spine", P(0, prm["neck"][1], prm["neck"][0]), P(0, prm["head"][1], prm["head"][0]))
    r.add("head", "neck", P(0, prm["head"][1], prm["head"][0]), P(0, prm["head"][1]-.03, .995))
    r.add("jaw", "head", P(0, prm["head"][1]-.09, prm["head"][0]), P(0, prm["head"][1]-.13, .98))
    prev = "root"
    for i, (uu, yy) in enumerate(prm["tail"]):
        nxt = prm["tail"][i+1] if i+1 < len(prm["tail"]) else (0, yy-.05)
        r.add(f"tail{i+1}", prev, P(0, yy, uu), P(0, nxt[1], nxt[0])); prev = f"tail{i+1}"
    w = prm["wing"]  # shoulder(u,y) elbow(x,y,u) tip(x,y,u)
    for s, sx in (("L", -1), ("R", 1)):
        r.add(f"wing.{s}", "spine", P(sx*.32, w[0][1], w[0][0]), P(sx*w[1][0], w[1][1], w[1][2]))
        r.add(f"wingMid.{s}", f"wing.{s}", P(sx*w[1][0], w[1][1], w[1][2]), P(sx*w[2][0], w[2][1], w[2][2]))
        r.add(f"wingTip.{s}", f"wingMid.{s}", P(sx*w[2][0], w[2][1], w[2][2]), P(sx*w[2][0], max(w[2][1]-.12, .01), max(w[2][2]-.18, 0)))
        r.add(f"leg.{s}", "root", P(sx*.3, prm["leg"][1], prm["leg"][0]), P(sx*.34, .14, prm["leg"][0]+.03))
        r.add(f"foot.{s}", f"leg.{s}", P(sx*.34, .14, prm["leg"][0]+.03), P(sx*.34, .015, prm["leg"][0]+.10))
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        for i in range(len(pos)):
            s = "L" if xn[i] < 0 else "R"; uu, yy = u[i,2], u[i,1]
            if uu > prm["neck"][0]: c = {"neck", "head"} | ({"jaw"} if yy < prm["head"][1]-.03 else set())
            elif abs(xn[i]) > .34 and uu < prm["neck"][0]: c = {f"wing.{s}", f"wingMid.{s}", f"wingTip.{s}", "spine"}
            elif uu < prm["tail"][0][0] and abs(xn[i]) < .4: c = {"tail1","tail2","tail3","root"}
            elif yy < .32 and uu > prm["leg"][0]-.14: c = {f"leg.{s}", f"foot.{s}", "root"}
            else: c = {"root","spine","neck","tail1","wing.L","wing.R"}
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}
            if kind == "idle":
                R["spine"] = [("x", S(ph, 2))]; R["head"] = [("y", S(ph*.5, 9, .4)), ("x", S(ph*2, 3))]
                R["jaw"] = [("x", 3 + 3*max(0, math.sin(ph*.5)))]
                for i in range(len(prm["tail"])): R[f"tail{i+1}"] = [("x", S(ph, 4, -i*.5)), ("y", S(ph, 3, -i*.4))]
                for s in "LR": R[f"wing.{s}"] = [("z", (1 if s=="L" else -1)*S(ph, 3))]
                return R, (0, .008*math.sin(ph*2), 0), {}
            if kind == "fly":
                for s in "LR":
                    sg = 1 if s == "L" else -1
                    R[f"wing.{s}"] = [("z", sg*38*math.sin(ph)), ("x", S(ph, 8, .6))]
                    R[f"wingMid.{s}"] = [("z", sg*30*math.sin(ph-.7))]
                    R[f"wingTip.{s}"] = [("z", sg*24*math.sin(ph-1.3))]
                    R[f"leg.{s}"] = [("x", 18)]
                R["root"] = [("x", -8 + S(ph, 4, .8))]
                R["head"] = [("x", S(ph, -3, .8))]; R["jaw"] = [("x", 6)]
                for i in range(len(prm["tail"])): R[f"tail{i+1}"] = [("x", S(ph, 6, -.5-i*.5))]
                return R, (0, .045*math.sin(ph+.9), 0), {}
            if kind == "squawk":
                k = math.sin(ph)**2
                R["spine"] = [("x", -7*k)]; R["neck"] = [("x", -10*k)]; R["head"] = [("x", -8*k)]
                R["jaw"] = [("x", 32*k+3)]
                for s in "LR": R[f"wing.{s}"] = [("z", (1 if s=="L" else -1)*20*k)]
                for i in range(len(prm["tail"])): R[f"tail{i+1}"] = [("x", -6*k)]
                return R, (0, .015*k, 0), {}
            # walk
            R["root"] = [("z", S(ph, 5)), ("x", S(ph*2, 2))]
            R["head"] = [("x", S(ph*2, 6)), ("y", S(ph, 3))]
            for s, off in (("L", 0), ("R", math.pi)):
                R[f"leg.{s}"] = [("x", -24*math.sin(ph+off))]
                R[f"foot.{s}"] = [("x", 18*max(0, math.sin(ph+off+2.2)))]
                R[f"wing.{s}"] = [("z", (1 if s=="L" else -1)*(4+3*math.sin(ph+off)))]
            for i in range(len(prm["tail"])): R[f"tail{i+1}"] = [("y", S(ph, 5, -i*.5))]
            return R, (0, .014*abs(math.sin(ph)), 0), {}
        return f
    def sniff(t):
        ph = 2*math.pi*t; k = .5 + .5*math.sin(ph); R = {}
        R["spine"] = [("x", 10*k)]; R["neck"] = [("x", 18*k)]
        R["head"] = [("x", 14*k), ("y", S(ph*2, 6))]; R["jaw"] = [("x", 4 + 6*max(0, math.sin(ph*3)))]
        for i in range(len(prm["tail"])): R[f"tail{i+1}"] = [("x", -8*k)]
        for s2 in "LR": R[f"wing.{s2}"] = [("z", (1 if s2=="L" else -1)*6*k)]
        return R, (0, -.02*k, .012*k), {}
    clips = [("idle", 2.2, 33, pose("idle")), ("walk", 1.0, 25, pose("walk")),
             ("run", .85, 25, pose("fly")), ("sniff", 2.0, 33, sniff),
             ("fly", .85, 25, pose("fly")), ("squawk", 1.6, 33, pose("squawk"))]
    return r, mask, clips, {}

def radial(slug, ctx, prm):
    """Jellyfish / octopus / kraken / coral / palm: center + radial chains."""
    r = Rig(ctx); P = ctx.P
    n = prm["n"]; cy = prm.get("cy", .55)
    r.add("root", None, P(0, prm.get("rooty", .18), .5), P(0, cy, .5))
    r.add("body", "root", P(0, cy, .5), P(0, prm.get("topy", .95), .5))
    chains = prm["chains"]  # list of (radius_frac, y) root->tip
    for k in range(n):
        th = 2*math.pi*k/n + prm.get("phase", 0)
        prev = "body" if prm.get("from_body") else "root"
        for i, (rad, yy) in enumerate(chains):
            pos = P(math.cos(th)*rad, yy, .5 + math.sin(th)*rad*ctx.size[0]/max(ctx.size[2],1e-9)*.5)
            # z fraction: radius in x-halfwidth units -> convert
            pos = np.array([ctx.c[0] + math.cos(th)*rad*ctx.size[0]/2,
                            ctx.mn[1] + yy*ctx.size[1],
                            ctx.c[2] + math.sin(th)*rad*ctx.size[0]/2])
            nxt = chains[i+1] if i+1 < len(chains) else (rad, max(yy-.15, .01))
            end = np.array([ctx.c[0] + math.cos(th)*nxt[0]*ctx.size[0]/2,
                            ctx.mn[1] + nxt[1]*ctx.size[1],
                            ctx.c[2] + math.sin(th)*nxt[0]*ctx.size[0]/2])
            r.add(f"chain{k}_{i+1}", prev, pos, end); prev = f"chain{k}_{i+1}"
    def mask(pos, node):
        u, xn = ctx.norm(pos)
        ang = np.arctan2(pos[:,2]-ctx.c[2], pos[:,0]-ctx.c[0])
        rad = np.hypot((pos[:,0]-ctx.c[0])/(ctx.size[0]/2), (pos[:,2]-ctx.c[2])/(ctx.size[0]/2))
        cand = []
        for i in range(len(pos)):
            yy = u[i,1]
            if yy > prm.get("body_above", 9) or rad[i] < prm.get("core_r", .30):
                c = {"root", "body"}
            else:
                k = int(round((ang[i]-prm.get("phase",0)) / (2*math.pi/n))) % n
                c = {f"chain{k}_{j+1}" for j in range(len(chains))} | {"root", "body"}
                if yy > prm.get("body_above", 9): c = {"body"}
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}; sc = {}
            amp = {"idle": 5, "sway": 9, "pulse": 13, "swim": 13, "reach": 16, "current": 10}.get(kind, 6)
            for k in range(n):
                th = 2*math.pi*k/n + prm.get("phase", 0)
                axis = (-math.sin(th), 0, math.cos(th))
                for i in range(len(chains)):
                    R[f"chain{k}_{i+1}"] = [(axis, amp*math.sin(ph - i*.8 + (k%2)*.5))]
            if kind in ("pulse", "swim"):
                k2 = .5 + .5*math.sin(ph)
                sc["body"] = (1+.10*k2, 1-.08*k2, 1+.10*k2)
                R["body"] = [("x", S(ph, 2))]
                return R, (0, .05*math.sin(ph+.8), 0), sc
            if kind == "reach":
                R["body"] = [("x", -6*math.sin(ph)**2)]
                return R, (0, .03*math.sin(ph)**2, .02*math.sin(ph)**2), sc
            R["body"] = [("z", S(ph, 2.2)), ("x", S(ph, 1.6, .7))]
            return R, (0, .012*math.sin(ph), 0), sc
        return f
    clips = [(name, dur, 33, pose(name)) for name, dur in prm["clips"]]
    if prm.get("creature"):
        have = {c[0] for c in clips}
        walk_src = "swim" if "swim" in have else "pulse"
        run_src = "reach" if "reach" in have else "swim"
        clips = [clips[0], ("walk", 1.8, 33, pose(walk_src)), ("run", 1.2, 33, pose(run_src)),
                 ("sniff", 2.2, 33, pose("reach" if "reach" in have else "pulse"))] + clips[1:]
    return r, mask, clips, {}

def crustacean(slug, ctx, prm):
    r = Rig(ctx); P = ctx.P; cy = prm.get("cy", .45)
    r.add("root", None, P(0, cy, .48), P(0, cy+.05, .62))
    r.add("thorax", "root", P(0, cy+.05, .62), P(0, cy+.08, .78))
    r.add("head", "thorax", P(0, cy+.08, .78), P(0, cy+.10, .95))
    prev = "root"
    for i, uu in enumerate(prm.get("tail", [.34, .20, .06])):
        r.add(f"tail{i+1}", prev, P(0, cy, uu), P(0, cy-.03, max(uu-.14, 0))); prev = f"tail{i+1}"
    for s, sx in (("L", -1), ("R", 1)):
        r.add(f"clawArm.{s}", "thorax", P(sx*.4, cy, .72), P(sx*.85, cy-.08, .84))
        r.add(f"claw.{s}", f"clawArm.{s}", P(sx*.85, cy-.08, .84), P(sx*.68, cy+.02, .99))
        r.add(f"antenna.{s}", "head", P(sx*.18, cy+.22, .84), P(sx*.62, cy+.42, .99))
        for i, uu in enumerate(prm["legs"]):
            r.add(f"leg{i+1}.{s}", "root", P(sx*.42, cy-.12, uu), P(sx*.98, .06, uu-.10))
            r.add(f"legTip{i+1}.{s}", f"leg{i+1}.{s}", P(sx*.98, .06, uu-.10), P(sx*1.02, .01, uu-.20))
    nlegs = len(prm["legs"])
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        for i in range(len(pos)):
            s = "L" if xn[i] < 0 else "R"; uu, yy = u[i,2], u[i,1]
            if uu > .68 and abs(xn[i]) > .38: c = {f"clawArm.{s}", f"claw.{s}", "thorax"}
            elif yy > cy+.24 and uu > .72: c = {f"antenna.{s}", "head"}
            elif abs(xn[i]) > .45 and yy < cy+.05 and uu < .78:
                k = min(range(nlegs), key=lambda k: abs(prm["legs"][k]-uu))
                c = {f"leg{k+1}.{s}", f"legTip{k+1}.{s}", "root"}
            elif uu < .42 and abs(xn[i]) < .55: c = {"tail1","tail2","tail3","root"}
            elif uu > .74: c = {"head", "thorax", f"antenna.{s}"}
            else: c = {"root", "thorax", "head", "tail1"}
            cand.append(c)
        return allowed_from(r, cand)
    def pose(kind):
        def f(t):
            ph = 2*math.pi*t; R = {}
            for s in "LR":
                R[f"antenna.{s}"] = [("x", S(ph*2, 7, 0 if s=="L" else .8)), ("z", (1 if s=="L" else -1)*S(ph, 5))]
            if kind == "idle":
                R["thorax"] = [("x", S(ph, 2))]; R["head"] = [("y", S(ph*.5, 5))]
                for i in range(3): R[f"tail{i+1}"] = [("y", S(ph, 3.5, -i*.5))]
                for s in "LR": R[f"clawArm.{s}"] = [("x", S(ph, 4, 0 if s=="L" else 1))]
                return R, (0, .006*math.sin(ph), 0), {}
            if kind == "snap":
                k = max(0, math.sin(ph))**3
                for s in "LR":
                    R[f"clawArm.{s}"] = [("x", -16*k), ("z", (1 if s=="L" else -1)*10*k)]
                    R[f"claw.{s}"] = [("x", -20*k)]
                R["thorax"] = [("x", -5*k)]; R["head"] = [("x", -6*k)]
                for i in range(3): R[f"tail{i+1}"] = [("x", 9*k)]
                return R, (0, .02*k, -.015*k), {}
            # walk (crab sideways sway, lobster forward scuttle)
            R["root"] = [("z", S(ph, 3)), ("y", S(ph, 3))]
            for s, soff in (("L", 0), ("R", math.pi)):
                for i in range(nlegs):
                    p = ph + soff + i*2.1
                    R[f"leg{i+1}.{s}"] = [("y", 20*math.sin(p)), ("z", (1 if s=="L" else -1)*8*max(0, math.sin(p+1)))]
                    R[f"legTip{i+1}.{s}"] = [("y", 14*math.sin(p-.7))]
                R[f"clawArm.{s}"] = [("x", S(ph, 6, soff))]
            for i in range(3): R[f"tail{i+1}"] = [("y", S(ph, 4, -i*.5))]
            return R, ((.02*math.sin(ph) if slug=="crab" else 0), .012*abs(math.sin(ph*2)), 0), {}
        return f
    def sniff(t):
        ph = 2*math.pi*t; k = .5 + .5*math.sin(ph); R = {}
        R["thorax"] = [("x", 6*k)]; R["head"] = [("x", 8*k), ("y", S(ph*2, 6))]
        for s2 in "LR":
            R[f"antenna.{s2}"] = [("x", S(ph*3, 12, 0 if s2=="L" else .8)), ("z", (1 if s2=="L" else -1)*S(ph*2, 8))]
            R[f"clawArm.{s2}"] = [("x", -8*k)]
        for i in range(3): R[f"tail{i+1}"] = [("x", 6*k)]
        return R, (0, -.008*k, .01*k), {}
    clips = [("idle", 2.2, 33, pose("idle")), ("walk", 1.0, 25, pose("walk")),
             ("run", .62, 25, pose("walk")), ("sniff", 2.0, 33, sniff),
             ("snap", 1.6, 33, pose("snap"))]
    return r, mask, clips, {}

def prop(slug, ctx, prm):
    """Functional prop rigs. prm: bones [(name,parent,fx,fy,fz,endfx,endfy,endfz)],
    mask rule name, clips [(name,dur,pose_fn)], rigid {node_suffix: bone}"""
    r = Rig(ctx); P = ctx.P
    for name, par, fx, fy, fz, ex, ey, ez in prm["bones"]:
        r.add(name, par, P(fx, fy, fz), P(ex, ey, ez))
    rule = prm.get("rule", "height")
    def mask(pos, node):
        u, xn = ctx.norm(pos); cand = []
        names = r.names()
        for i in range(len(pos)):
            uu, yy = u[i,2], u[i,1]
            if rule == "ship":
                if yy < .36: c = {"root", "stern" if uu < .4 else "bow"}
                else:
                    masts = [n for n in names if n.startswith("mast")]
                    # nearest mast by u of its base
                    bu = {b[0]: (b[2][2]-ctx.mn[2])/ctx.size[2] for b in r.bones}
                    c = {min(masts, key=lambda m: abs(bu[m]-uu)), "root"} if masts else {"root"}
            elif rule == "height":
                # bands along bone list order (root..top)
                band = min(int(yy * len(names)), len(names)-1)
                c = {names[max(band-1,0)], names[band], names[min(band+1, len(names)-1)]}
            elif rule == "length":
                band = min(int(uu * len(names)), len(names)-1)
                c = {names[max(band-1,0)], names[band], names[min(band+1, len(names)-1)]}
            elif rule == "lengthx":
                band = min(int((xn[i]+1)/2 * len(names)), len(names)-1)
                c = {names[max(band-1,0)], names[band], names[min(band+1, len(names)-1)]}
            elif rule == "barrel":  # cannon: barrel upper-front, carriage rest
                c = {"barrel", "root"} if (yy > .48 and uu > .3) else {"root", "carriage"}
            elif rule == "corners":
                c = {"root", f"corner{1 if xn[i]<0 else 2}" if uu < .5 else f"corner{3 if xn[i]<0 else 4}"}
            else: c = set(names)
            cand.append(c)
        return allowed_from(r, cand)
    clips = [(n, d, 33, f) for n, d, f in prm["clips"]]
    return r, mask, clips, prm.get("rigid", {})

def ship_clips(extra=None):
    def idle(t):
        ph = 2*math.pi*t; R = {"root": [("z", S(ph, 1.6)), ("x", S(ph, 1.0, .8))]}
        for m in ("mast1","mast2","mast3"): R[m] = [("z", S(ph, 1.2, .5))]
        return R, (0, .008*math.sin(ph+.6), 0), {}
    def sail(t):
        ph = 2*math.pi*t
        R = {"root": [("z", 3.5 + S(ph, 2.6)), ("x", S(ph, 1.8, .8))],
             "bow": [("x", S(ph, 1.5, .4))], "stern": [("x", S(ph, -1.5, .4))]}
        for i, m in enumerate(("mast1","mast2","mast3")):
            R[m] = [("z", S(ph, 2.4, .5+i*.4)), ("x", S(ph, 1.6, i*.5))]
        for pn in ("pennant1","pennant2","pennant3"):
            R[pn] = [("y", S(ph*2, 16)), ("z", S(ph*2, 8, .7))]
        R["rudder"] = [("y", S(ph, 14))]; R["capstan"] = [("y", 40*math.sin(ph))]
        return R, (0, .016*math.sin(ph+.6), 0), {}
    return [("idle", 3.2, idle), ("sail", 3.2, sail)]

def lid_clips(bone="lid", sign=-1, amt=72):
    def idle(t):
        ph = 2*math.pi*t
        return {"root": [("z", S(ph, .8))]}, (0, .004*math.sin(ph), 0), {}
    def open_(t):
        k = (math.sin(2*math.pi*t - math.pi/2) + 1) / 2  # 0->1->0 smooth
        return {bone: [("x", sign*amt*k)], "root": [("x", -2*k)]}, (0, .01*k, 0), {}
    return [("idle", 2.6, idle), ("open", 2.6, open_)]

# ---------------- per-slug specs ----------------
def spec(slug, ctx):
    P = ctx.P
    if slug == "realistic-t-rex":
        return biped(slug, ctx, dict(hip=(.52,.55), chest=(.70,.68), neck=(.80,.78), head=(.88,.82), legx=.52, armx=.30, taily=.66))
    if slug == "velociraptor":
        return biped(slug, ctx, dict(hip=(.68,.58), chest=(.82,.64), neck=(.90,.74), head=(.95,.80), legx=.55, armx=.35, taily=.68))
    if slug == "brachiosaurus":
        return quadruped(slug, ctx, dict(rear=(.54,.36), front=(.79,.40),
            neck=[(.84,.52),(.88,.70),(.92,.86)], head=(.96,.95), legx=.55, taily=.16))
    if slug == "triceratops":
        return quadruped(slug, ctx, dict(rear=(.36,.45), front=(.70,.48),
            neck=[(.80,.52)], head=(.90,.55), legx=.55, taily=.34))
    if slug == "stegosaurus":
        return quadruped(slug, ctx, dict(rear=(.50,.42), front=(.79,.45),
            neck=[(.87,.44)], head=(.94,.48), legx=.5, taily=.36))
    if slug == "spinosaurus":
        return quadruped(slug, ctx, dict(rear=(.50,.42), front=(.77,.46),
            neck=[(.85,.56)], head=(.93,.52), legx=.55, taily=.34))
    if slug == "plesiosaur":
        return swimmer(slug, ctx, dict(cy=.30, rootu=.48, neck=[(.74,.42),(.84,.68),(.92,.88)],
            head=(.97,.94), tail=[.34,.20,.08,.01], roar=True,
            fins=[("frontFlipper",.66,.22,.95,.06,.74,"chest"),("rearFlipper",.30,.20,.95,.05,.22,"root")]))
    if slug == "pterodactyl":
        return winged(slug, ctx, dict(body=(.55,.45), neck=(.74,.66), head=(.84,.76),
            tail=[(.40,.40),(.28,.34)], wing=[(.58,.58),(.88,.26,.38),(.96,.06,.14)], leg=(.62,.34)))
    if slug == "parrot":
        return winged(slug, ctx, dict(body=(.56,.40), neck=(.76,.60), head=(.87,.72),
            tail=[(.40,.30),(.20,.16),(.03,.05)], wing=[(.62,.54),(.86,.40,.48),(.96,.26,.30)], leg=(.62,.26)))
    if slug == "dolphin":
        return swimmer(slug, ctx, dict(cy=.48, rootu=.52, neck=[(.84,.52)], head=(.93,.52),
            tail=[.38,.24,.11,.02], fins=[("pectoral",.70,.30,.95,.08,.60,"chest")]))
    if slug == "great-white-shark":
        return swimmer(slug, ctx, dict(cy=.50, rootu=.52, neck=[(.82,.50)], head=(.92,.50), lateral=True,
            tail=[.38,.24,.11,.02], fins=[("pectoral",.68,.30,.98,.06,.58,"chest")]))
    if slug == "humpback-whale":
        return swimmer(slug, ctx, dict(cy=.62, rootu=.52, neck=[(.80,.66)], head=(.92,.68),
            tail=[.38,.24,.11,.02], fins=[("pectoral",.58,.30,1.0,.04,.50,"chest")]))
    if slug == "clownfish":
        return swimmer(slug, ctx, dict(cy=.50, rootu=.55, neck=[(.80,.50)], head=(.90,.50), lateral=True,
            tail=[.36,.20,.08,.01], fins=[("pectoral",.68,.38,.85,.22,.62,"chest")]))
    if slug == "sea-turtle":
        return swimmer(slug, ctx, dict(cy=.52, rootu=.48, neck=[(.80,.55)], head=(.91,.58),
            tail=[.30,.16,.05,.01],
            fins=[("frontFlipper",.66,.34,.98,.06,.76,"chest"),("rearFlipper",.28,.30,.88,.06,.18,"root")]))
    if slug == "seal":
        return swimmer(slug, ctx, dict(cy=.42, rootu=.48, neck=[(.82,.50)], head=(.92,.54),
            tail=[.32,.18,.07,.01],
            fins=[("frontFlipper",.70,.24,.85,.05,.78,"chest"),("rearFlipper",.14,.20,.62,.05,.04,"root")]))
    if slug == "jellyfish":
        return radial(slug, ctx, dict(n=8, cy=.72, rooty=.55, topy=.96, core_r=.34, body_above=.66,
            chains=[(.52,.52),(.46,.28),(.38,.04)], creature=True, clips=[("idle",2.8),("pulse",2.0),("swim",2.0)]))
    if slug == "octopus":
        return radial(slug, ctx, dict(n=8, cy=.58, rooty=.30, topy=.92, core_r=.36, body_above=.62,
            chains=[(.48,.30),(.82,.13),(.98,.04)], creature=True, clips=[("idle",3.0),("swim",2.2),("reach",2.6)]))
    if slug == "kraken":
        return radial(slug, ctx, dict(n=8, cy=.68, rooty=.35, topy=.97, core_r=.34, body_above=.66,
            chains=[(.50,.34),(.84,.15),(.98,.04)], creature=True, clips=[("idle",3.2),("swim",2.4),("reach",2.8)]))
    if slug == "lobster":
        return crustacean(slug, ctx, dict(cy=.45, legs=[.40,.54,.68]))
    if slug == "crab":
        return crustacean(slug, ctx, dict(cy=.48, tail=[.36,.24,.12], legs=[.28,.46,.62]))
    if slug.startswith("coral"):
        return radial(slug, ctx, dict(n=7, cy=.42, rooty=.08, topy=.80, core_r=.30, body_above=9,
            chains=[(.55,.62),(.80,.88)], from_body=True, clips=[("idle",3.4),("current",2.6)]))
    if slug == "palm-tree":
        return radial(slug, ctx, dict(n=7, cy=.62, rooty=.05, topy=.84, core_r=.16, body_above=.80,
            chains=[(.62,.96),(.98,.82)], from_body=True, clips=[("idle",3.4),("sway",2.6)]))
    # ---- pirate props ----
    if slug in ("galleon", "pirate-ship", "pirate-sloop"):
        bones = [("root",None,0,.22,.5, 0,.3,.62), ("stern","root",0,.32,.14, 0,.36,.3),
                 ("bow","root",0,.32,.86, 0,.36,.98)]
        mast_us = [.30,.52,.74] if slug != "pirate-sloop" else [.42,.66]
        for i, uu in enumerate(mast_us):
            bones.append((f"mast{i+1}","root",0,.34,uu, 0,.96,uu))
        rigid = {}
        if slug == "pirate-ship":
            for i, uu in enumerate(mast_us):
                bones.append((f"pennant{i+1}",f"mast{i+1}",0,.96,uu, 0,.99,uu-.08))
                rigid[f"pennant_{['fore','main','mizzen'][i]}"] = f"pennant{i+1}"
            bones += [("rudder","stern",0,.16,.05, 0,.02,.02), ("capstan","root",0,.36,.56, 0,.44,.56)]
            rigid.update({"rudder":"rudder","capstan":"capstan","lantern_glass":"stern"})
        else:
            rigid.update({"lamp_flame":"stern","lamp_glass":"stern","window_glow":"stern"})
        return prop(slug, ctx, dict(bones=bones, rule="ship", clips=ship_clips(), rigid=rigid))
    if slug in ("sea-chest", "treasure-chest", "underwater-treasure-trove"):
        return prop(slug, ctx, dict(rule="height", rigid={"lid":"lid"},
            bones=[("root",None,0,.25,.5, 0,.45,.5), ("lid","root",0,.62,.18, 0,.85,.55)],
            clips=lid_clips("lid", -1, 68)))
    if slug == "compass":
        return prop(slug, ctx, dict(rule="height", rigid={"lid":"lid","glass":"root"},
            bones=[("root",None,0,.18,.5, 0,.3,.5), ("lid","root",0,.55,.16, 0,.95,.3)],
            clips=lid_clips("lid", 1, 55)))
    if slug == "ship-wheel":
        def idle(t):
            ph=2*math.pi*t; return {"helm":[("z",S(ph,7))]}, (0,0,0), {}
        def steer(t):
            ph=2*math.pi*t; return {"helm":[("z",150*math.sin(ph))],"root":[("z",S(ph,1.5))]}, (0,0,0), {}
        return prop(slug, ctx, dict(rule="height", rigid={"helm":"helm"},
            bones=[("root",None,0,.2,.5, 0,.45,.5), ("helm","root",0,.68,.5, 0,.95,.5)],
            clips=[("idle",3.0,idle),("steer",3.2,steer)]))
    if slug == "ship-cannon":
        def idle(t):
            ph=2*math.pi*t; return {"barrel":[("x",S(ph,1.2))]}, (0,0,0), {}
        def fire(t):
            k = math.exp(-6*t) * math.sin(math.pi*min(t*3,1)) if t < .5 else 0
            return {"barrel":[("x",-7*k)],"root":[("x",-2*k)]}, (0,.012*k,-.06*k), {}
        return prop(slug, ctx, dict(rule="barrel",
            bones=[("root",None,0,.3,.42, 0,.45,.55), ("carriage","root",0,.22,.35, 0,.35,.55),
                   ("barrel","root",0,.66,.45, 0,.72,.97)],
            clips=[("idle",2.8,idle),("fire",1.8,fire)]))
    if slug == "cutlass":
        def idle(t):
            ph=2*math.pi*t; return {"blade1":[("z",S(ph,2))],"blade2":[("z",S(ph,3,.5))]}, (0,.01*math.sin(ph),0), {}
        def swing(t):
            ph=2*math.pi*t; k=math.sin(ph)
            return {"root":[("z",-38*k),("y",20*math.sin(ph-.6))],
                    "blade1":[("z",-16*math.sin(ph-.5))],"blade2":[("z",-14*math.sin(ph-1.0))],
                    "tip":[("z",-10*math.sin(ph-1.5))]}, (0,.03*abs(k),0), {}
        return prop(slug, ctx, dict(rule="lengthx",
            bones=[("root",None,-.85,.45,.5, -.6,.45,.5), ("blade1","root",-.45,.5,.5, -.1,.55,.5),
                   ("blade2","blade1",.05,.58,.5, .45,.62,.5), ("tip","blade2",.6,.65,.5, .97,.7,.5)],
            clips=[("idle",2.8,idle),("swing",1.4,swing)]))
    if slug == "lighthouse":
        def idle(t):
            ph=2*math.pi*t; return {"lamp":[("y",S(ph,4))]}, (0,0,0), {}
        def beacon(t):
            return {"lamp":[("y",360*t)],"tower":[("z",.4*math.sin(2*math.pi*t))]}, (0,0,0), {}
        return prop(slug, ctx, dict(rule="height",
            bones=[("root",None,0,.12,.5, 0,.35,.5), ("tower","root",0,.45,.5, 0,.78,.5),
                   ("lamp","tower",0,.90,.5, 0,.99,.5)],
            clips=[("idle",3.2,idle),("beacon",4.0,beacon)]))
    if slug in ("pirate-hideout", "tropical-island"):
        def idle(t):
            ph=2*math.pi*t
            return {"top":[("z",S(ph,1.6)),("x",S(ph,1.2,.7))],"root":[("z",S(ph,.7))]}, (0,.008*math.sin(ph),0), {}
        def bob(t):
            ph=2*math.pi*t
            return {"top":[("z",S(ph,3.2)),("x",S(ph,2.4,.7))],"root":[("z",S(ph,1.8)),("x",S(ph,1.2,.5))]}, (0,.02*math.sin(ph+.5),0), {}
        return prop(slug, ctx, dict(rule="height",
            rigid={"lamp_flame":"top","lamp_glass":"top","window_glow":"top"},
            bones=[("root",None,0,.15,.5, 0,.4,.5), ("top","root",0,.62,.5, 0,.95,.5)],
            clips=[("idle",3.2,idle),("bob",2.8,bob)]))
    if slug == "map":
        def idle(t):
            ph=2*math.pi*t; R={}
            for i in range(4): R[f"corner{i+1}"]=[("x",S(ph,4,i*.8))]
            return R,(0,.01*math.sin(ph),0),{}
        def curl(t):
            k=(math.sin(2*math.pi*t-math.pi/2)+1)/2; R={}
            for i in range(4): R[f"corner{i+1}"]=[("x",-34*k),("z",(12 if i%2 else -12)*k)]
            return R,(0,.03*k,0),{}
        return prop(slug, ctx, dict(rule="corners",
            bones=[("root",None,0,.5,.5, 0,.6,.5),
                   ("corner1","root",-.85,.5,.12, -.98,.55,.02), ("corner2","root",.85,.5,.12, .98,.55,.02),
                   ("corner3","root",-.85,.5,.88, -.98,.55,.98), ("corner4","root",.85,.5,.88, .98,.55,.98)],
            clips=[("idle",2.8,idle),("curl",2.6,curl)]))
    if slug in ("rum-barrel", "cannonball-pile", "treasure-pile", "ship-anchor"):
        def idle(t):
            ph=2*math.pi*t
            return {"top":[("z",S(ph,1.8)),("x",S(ph,1.4,.6))]}, (0,.005*math.sin(ph),0), {}
        def bounce(t):
            k=abs(math.sin(math.pi*t))
            return {"top":[("z",7*math.sin(2*math.pi*t))],"root":[("z",3*math.sin(2*math.pi*t))]}, (0,.035*k,0), {"top":(1+.05*k,1-.04*k,1+.05*k)}
        return prop(slug, ctx, dict(rule="height",
            bones=[("root",None,0,.22,.5, 0,.5,.5), ("top","root",0,.68,.5, 0,.97,.5)],
            clips=[("idle",2.8,idle),("bounce",1.6,bounce)]))
    raise ValueError(f"no spec for {slug}")

# ---------------- rig one GLB ----------------
def rig_glb(slug, src, dst):
    j, binbuf = load_glb(src)
    # world bounds over all primitives
    prims = []  # (node_idx, node_name, prim, world_pos, tris)
    allpos = []
    for ni, node in enumerate(j["nodes"]):
        if "mesh" not in node: continue
        t = np.array(node.get("translation", [0,0,0]), float)
        for prim in j["meshes"][node["mesh"]]["primitives"]:
            pos = read_acc(j, binbuf, prim["attributes"]["POSITION"]).astype(float) + t
            if "indices" in prim:
                tris = read_acc(j, binbuf, prim["indices"]).reshape(-1, 3).astype(np.int64)
            else:
                tris = np.arange(len(pos)).reshape(-1, 3)
            prims.append([ni, node.get("name",""), prim, pos, tris])
            allpos.append(pos)
    P = np.vstack(allpos)
    ctx = Ctx(P.min(0), P.max(0))
    rig, mask_fn, clips, rigid_map = spec(slug, ctx)
    names = rig.names(); idx = {n: i for i, n in enumerate(names)}

    def append(data, target=None):
        while len(binbuf) % 4: binbuf.append(0)
        bv = {"buffer": 0, "byteOffset": len(binbuf), "byteLength": len(data)}
        if target: bv["target"] = target
        j["bufferViews"].append(bv); binbuf.extend(data)
        return len(j["bufferViews"]) - 1
    def accessor(data, comp, typ, count, minmax=False):
        bv = append(data)
        acc = {"bufferView": bv, "componentType": comp, "type": typ, "count": count}
        if minmax:
            a = np.frombuffer(data, dtype="<f4")
            acc["min"], acc["max"] = [float(a.min())], [float(a.max())]
        j["accessors"].append(acc)
        return len(j["accessors"]) - 1

    for ni, node_name, prim, pos, tris in prims:
        rigid = None
        for suffix, bone in rigid_map.items():
            if node_name.endswith("_" + suffix) or node_name == suffix:
                rigid = idx[bone]
        allowed = mask_fn(pos, node_name) if rigid is None else None
        joints, weights = compute_weights(pos, tris, rig, allowed, rigid)
        prim["attributes"]["JOINTS_0"] = accessor(joints.tobytes(), 5123, "VEC4", len(pos))
        prim["attributes"]["WEIGHTS_0"] = accessor(weights.tobytes(), 5126, "VEC4", len(pos))

    # joint nodes under an armature root
    pos_of = {b[0]: b[2] for b in rig.bones}
    node_of = {}
    armature = {"name": slug + "_armature", "children": []}
    j["nodes"].append(armature); arm_idx = len(j["nodes"]) - 1
    for name, par, pos, end in rig.bones:
        rel = pos - (pos_of[par] if par else 0)
        j["nodes"].append({"name": name, "translation": [float(v) for v in rel]})
        node_of[name] = len(j["nodes"]) - 1
    for name, par, pos, end in rig.bones:
        kids = [node_of[b[0]] for b in rig.bones if b[1] == name]
        if kids: j["nodes"][node_of[name]]["children"] = kids
        if par is None: armature["children"].append(node_of[name])
    j["scenes"][j.get("scene", 0)]["nodes"].append(arm_idx)

    ibm = np.zeros((len(rig.bones), 16), np.float32)
    for i, (name, par, pos, end) in enumerate(rig.bones):
        m = np.eye(4); m[:3, 3] = -pos
        ibm[i] = m.T.ravel()  # column-major
    skin = {"name": slug + "_skin",
            "joints": [node_of[n] for n in names],
            "inverseBindMatrices": accessor(ibm.tobytes(), 5126, "MAT4", len(rig.bones)),
            "skeleton": arm_idx}
    j["skins"] = [skin]
    for ni, *_ in prims:
        j["nodes"][ni]["skin"] = 0

    # animations
    j["animations"] = []
    root_bind = pos_of[names[0]] if rig.bones[0][1] is None else np.zeros(3)
    # root bone may not be bones[0] for props (it is); find parentless
    roots = [b[0] for b in rig.bones if b[1] is None]
    for cname, dur, frames, pose_fn in clips:
        times = np.linspace(0, dur, frames).astype(np.float32)
        t_acc = accessor(times.tobytes(), 5126, "SCALAR", frames, minmax=True)
        samplers, channels = [], []
        rot_vals = {n: [] for n in names}
        root_vals = {n: [] for n in roots}
        scale_vals = {}
        for fi in range(frames):
            t = fi / (frames - 1)
            R, off, sc = pose_fn(t)
            for n in names:
                rot_vals[n].append(compose(R.get(n, [])))
            for rn in roots:
                o = np.array(off, float) * ctx.size if rn == roots[0] else np.zeros(3)
                root_vals[rn].append(pos_of[rn] + o)
            for n, s in sc.items():
                scale_vals.setdefault(n, []).append(s)
        for n in names:
            vals = np.array(rot_vals[n], np.float32)
            if np.allclose(vals, [0,0,0,1], atol=1e-6): continue
            for i in range(1, len(vals)):  # sign continuity
                if np.dot(vals[i], vals[i-1]) < 0: vals[i] = -vals[i]
            samplers.append({"input": t_acc, "output": accessor(vals.tobytes(), 5126, "VEC4", frames),
                             "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers)-1,
                             "target": {"node": node_of[n], "path": "rotation"}})
        for rn in roots:
            vals = np.array(root_vals[rn], np.float32)
            if np.allclose(vals, pos_of[rn], atol=1e-7): continue
            samplers.append({"input": t_acc, "output": accessor(vals.tobytes(), 5126, "VEC3", frames),
                             "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers)-1,
                             "target": {"node": node_of[rn], "path": "translation"}})
        for n, lst in scale_vals.items():
            if len(lst) < frames: lst = lst + [lst[-1]] * (frames - len(lst))
            vals = np.array(lst, np.float32)
            samplers.append({"input": t_acc, "output": accessor(vals.tobytes(), 5126, "VEC3", frames),
                             "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers)-1,
                             "target": {"node": node_of[n], "path": "scale"}})
        j["animations"].append({"name": cname, "samplers": samplers, "channels": channels})
    j["buffers"][0]["byteLength"] = len(binbuf)
    save_glb(dst, j, binbuf)
    return {"joints": len(rig.bones), "animations": [c[0] for c in clips],
            "bytes": os.path.getsize(dst)}

def main():
    man_path = os.path.join(REPO, "manifest.json")
    man = json.load(open(man_path))
    only = sys.argv[1:] or None
    done = []
    for m in man["models"]:
        if m["rigged"] and not (only and m["slug"] in only): continue
        if only and m["slug"] not in only: continue
        slug = m["slug"]
        src = os.path.join(BACKUP, slug + ".glb")
        dst = os.path.join(REPO, m["file"])
        info = rig_glb(slug, src, dst)
        m["rigged"] = True
        m["joints"] = info["joints"]
        m["animations"] = info["animations"]
        m["bytes"] = info["bytes"]
        m["sha256"] = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        m["rigging"] = "auto-rigged in-repo (tools/rig_static.py): skeleton + region-masked smoothed weights + procedural clips"
        done.append((slug, info["joints"], info["animations"]))
        print(slug, info["joints"], "joints", info["animations"], info["bytes"])
    man["totalBytes"] = sum(m["bytes"] for m in man["models"])
    man["notes"] = ("Phone-ready decimations (~24k triangles, 1024px base color / 512px "
                    "normal+roughness). Every model is rigged: Grab3D rigged set keeps its "
                    "skeleton + clips; dinosaurs/ocean/pirate models were auto-rigged in-repo "
                    "(tools/rig_static.py) with procedural clips. Pull any model by its "
                    "pullUrl or relative file path.")
    json.dump(man, open(man_path, "w"), indent=2)
    print("rigged", len(done), "models; totalBytes", man["totalBytes"])

if __name__ == "__main__":
    main()
