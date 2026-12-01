"""Exact preview of adding one domain scale factor g_k per category on top of a
saved category_fields solve (obs-space). Appending a block with operator F
(columns f_k = H_k 1, the category's modeled enhancement) and prior N(1, s^2 I)
gives, by Woodbury, posterior cov (I/s^2 + F' G^-1 F)^-1 and mean
1 + cov F' G^-1 d, with G, d from the existing solve."""
import sys, json, zipfile, numpy as np, netCDF4
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.linalg import cho_solve, solve_triangular

run = sys.argv[1]
z = zipfile.ZipFile(f"{run}/factors.npz")

def member(name, mmap=False):
    info = z.getinfo(name)
    if not mmap:
        return np.load(z.open(name))
    with z.open(name) as fh:
        version = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
        hdr = fh.tell()
    off = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra) + hdr
    # local header extra may differ from central; read it
    with open(z.filename, "rb") as f:
        f.seek(info.header_offset + 26); n, m = (int(v) for v in np.frombuffer(f.read(4), "<u2"))
    off = info.header_offset + 30 + n + m + hdr
    return np.memmap(z.filename, dtype=dtype, mode="r", offset=off, shape=shape,
                     order="F" if fortran else "C")

lay = json.load(open(f"{run}/layout.json"))
blocks = lay["blocks"]; sablk = lay["posterior"]["Sa"]["blocks"]
W = member("W.npy", mmap=True)
n_state, n_obs = W.shape
L = member("G_chol.npy"); xa = member("xa.npy"); mean = member("mean.npy")
ds = netCDF4.Dataset(f"{run}/fields.nc")

cats = lay["gridded_blocks"]
F = np.zeros((n_obs, len(cats))); s0 = 0; Hxa = np.zeros(n_obs)
for b, cov in zip(blocks, sablk):
    sl = slice(s0, s0 + b["size"]); s0 += b["size"]
    i = blocks.index(b)
    if cov["type"] == "diagonal":
        var = member(f"Sa.b{i}.var.npy")
        Hb = None
        acc = np.zeros(n_obs); acx = np.zeros(n_obs)
        for r0 in range(sl.start, sl.stop, 4000):
            r1 = min(r0 + 4000, sl.stop)
            blk = np.asarray(W[r0:r1]) / var[r0 - sl.start:r1 - sl.start, None]
            acc += blk.sum(0); acx += xa[r0:r1] @ blk
    else:
        S = sp.csc_matrix((member(f"Sa.b{i}.data.npy"), member(f"Sa.b{i}.indices.npy"),
                           member(f"Sa.b{i}.indptr.npy")), shape=tuple(cov["shape"]))
        lu = spla.splu(S)
        y1 = lu.solve(np.ones(b["size"])); yx = lu.solve(np.asarray(xa[sl], float))
        acc = np.zeros(n_obs); acx = np.zeros(n_obs)
        for r0 in range(sl.start, sl.stop, 4000):
            r1 = min(r0 + 4000, sl.stop); blk = np.asarray(W[r0:r1])
            acc += y1[r0 - sl.start:r1 - sl.start] @ blk; acx += yx[r0 - sl.start:r1 - sl.start] @ blk
    Hxa += acx
    if b["name"] in cats:
        F[:, cats.index(b["name"])] = acc

keep = np.asarray(ds["outlier_flag"][:]) == 0   # receptors in the solve (drops excluded legs / outliers)
if keep.sum() != n_obs:
    raise SystemExit(f"kept receptors {keep.sum()} != n_obs {n_obs}")
pm = np.asarray(ds["prior_modeled"][:])[keep]
print(f"check: H xa vs prior_modeled  max|diff| {np.abs(Hxa - pm).max():.2e}  (|pm| max {np.abs(pm).max():.3f})")
# d = z - H xa ; z = obs - background(offset-corrected) per the pipeline
cands = {"enh-pm": np.asarray(ds["enhancement"][:])[keep] - pm}
Gi = lambda v: cho_solve((L, True), v)
for k, d in cands.items():
    dx = np.zeros(n_state); Gd = Gi(d)
    for r0 in range(0, n_state, 20000):
        r1 = min(r0 + 20000, n_state); dx[r0:r1] = np.asarray(W[r0:r1]) @ Gd
    print(f"check: W G^-1 d vs mean-xa ({k}) max|diff| {np.abs(dx - (mean - xa)).max():.2e}  (max|mean-xa| {np.abs(mean-xa).max():.2e})")
d = cands["enh-pm"]

GiF = Gi(F); M = F.T @ GiF; bvec = GiF.T @ d
print("category fingerprint signal (ppm, rms over receptors):",
      {c: round(float(np.sqrt((F[:, k] ** 2).mean())), 4) for k, c in enumerate(cats)})
print("info-only sigma(g_k) = 1/sqrt(diag F'G^-1F):", {c: round(1 / np.sqrt(M[k, k]), 3) for k, c in enumerate(cats)})
for s in [0.5, 1.0, 2.0]:
    C = np.linalg.inv(np.eye(len(cats)) / s ** 2 + M); g = 1 + C @ bvec
    sd = np.sqrt(np.diag(C)); R = C / np.outer(sd, sd)
    print(f"prior sd {s}: g = " + ", ".join(f"{c} {g[k]:.2f}±{sd[k]:.2f}" for k, c in enumerate(cats)))
    print("   corr:", np.array2string(R, precision=2, suppress_small=True).replace("\n", " "))
