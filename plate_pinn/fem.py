"""FE reference for the quarter plate with a hole (scikit-fem, P2 Lagrange, gmsh mesh graded
towards the hole). Everything is in the same hatted units as the PINN (see scaling.py):
lengths / W, stresses / sigma0, stiffness / E1, displacements * E1 / (sigma0 W).

Stresses are recovered by L2 projection of C.eps(u_h) onto the continuous P2 space; the
SCF is the projected sigma_xx at the hole vertex (0, R) (a mesh node), and the peak is the
maximum over the hole-edge nodes.

Reference files (.npz) store the mesh and the P2 dof vectors, so the reference can be
evaluated at any point (probes) without re-solving.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from skfem import Basis, BilinearForm, ElementTriP2, ElementVector, FacetBasis, LinearForm, MeshTri, asm, condense, solve

from .metrics import FIELDS, predict, rel_l2
from .physics import STRESS

# --------------------------------------------------------------------------- mesh


def mesh_quarter_hole(W: float, H: float, R: float, h_hole: float, h_far: float, growth: float = 0.25) -> MeshTri:
    """Unstructured triangles on [0,W]x[0,H] minus the disc r < R (R = 0: plain rectangle).
    Element size h_hole on the hole edge, growing linearly (slope `growth`) to h_far."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("plate")
        occ = gmsh.model.occ
        rect = occ.addRectangle(0, 0, 0, W, H)
        if R > 0:
            disk = occ.addDisk(0, 0, 0, R, R)
            occ.cut([(2, rect)], [(2, disk)])
        occ.synchronize()
        hole_curves = []
        for dim, tag in gmsh.model.getEntities(1):
            # The hole arc is the only curve whose midpoint lies on r = R (OCC bounding boxes are padded,
            # so they are not used for this test).
            lo, hi = gmsh.model.getParametrizationBounds(dim, tag)
            xm, ym, _ = gmsh.model.getValue(dim, tag, [0.5 * (lo[0] + hi[0])])
            if R > 0 and abs(math.hypot(xm, ym) - R) < 1e-6 * R:
                hole_curves.append(tag)
        if R > 0 and len(hole_curves) != 1:
            raise RuntimeError(f"expected one hole curve, found {hole_curves}")
        if hole_curves:
            f_d = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_d, "CurvesList", hole_curves)
            gmsh.model.mesh.field.setNumber(f_d, "Sampling", 400)
            f_t = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_t, "InField", f_d)
            gmsh.model.mesh.field.setNumber(f_t, "SizeMin", h_hole)
            gmsh.model.mesh.field.setNumber(f_t, "SizeMax", h_far)
            gmsh.model.mesh.field.setNumber(f_t, "DistMin", 0.0)
            gmsh.model.mesh.field.setNumber(f_t, "DistMax", max((h_far - h_hole) / growth, 1e-9))
            gmsh.model.mesh.field.setAsBackgroundMesh(f_t)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", h_far)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h_far)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
        gmsh.model.mesh.generate(2)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        etypes, _, enodes = gmsh.model.mesh.getElements(2)
    finally:
        gmsh.finalize()
    tri = np.asarray(enodes[list(etypes).index(2)], dtype=np.int64).reshape(-1, 3)
    xyz = np.asarray(coords).reshape(-1, 3)
    used = np.unique(tri)
    index = {int(t): i for i, t in enumerate(tags)}
    rows = np.array([index[int(t)] for t in used])
    remap = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    remap[used] = np.arange(used.size)
    p = xyz[rows, :2].T.copy()
    t = remap[tri].T.copy()
    # Snap boundary coordinates (gmsh returns them to ~1e-16; makes facet selection exact).
    for k, v in ((0, 0.0), (0, W), (1, 0.0), (1, H)):
        p[k, np.abs(p[k] - v) < 1e-12] = v
    return MeshTri(p, t)


# --------------------------------------------------------------------------- solve


def _eps(w):
    g = w.grad
    return (g[0, 0], g[1, 1], g[0, 1] + g[1, 0])  # engineering shear strain


def _forms(C: np.ndarray):
    @BilinearForm
    def stiffness(u, v, w):
        eu, ev = _eps(u), _eps(v)
        return sum(ev[i] * C[i, j] * eu[j] for i in range(3) for j in range(3))

    return stiffness


def solve_elasticity(mesh: MeshTri, C: np.ndarray, W: float, H: float, dirichlet=None, traction_right=1.0):
    """Plane stress, Voigt stiffness C (3x3, hatted). Default BCs = quarter plate:
    u = 0 on x = 0, v = 0 on y = 0, t = (traction_right, 0) on x = W, other edges free.
    `dirichlet(x) -> (u, v)` instead prescribes the displacement on the whole boundary.
    Returns (basis, x) with the vector P2 dof vector x."""
    C = np.asarray(C, dtype=float)
    e = ElementVector(ElementTriP2())
    basis = Basis(mesh, e, intorder=4)
    K = asm(_forms(C), basis)
    f = np.zeros(basis.N)
    if dirichlet is None:
        right = mesh.facets_satisfying(lambda x: np.isclose(x[0], W))
        fb = FacetBasis(mesh, e, facets=right, intorder=4)

        @LinearForm
        def load(v, w):
            return traction_right * v.value[0]

        f = asm(load, fb)
        D = np.concatenate([basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all("u^1"),
                            basis.get_dofs(lambda x: np.isclose(x[1], 0.0)).all("u^2")])
        x = solve(*condense(K, f, D=D))
    else:
        bdofs = basis.get_dofs()
        D = bdofs.all()
        x = np.zeros(basis.N)
        # Interpolate the prescribed field at the boundary dof locations (P2: vertices + edge midpoints).
        loc = basis.doflocs
        uv = dirichlet(loc)
        comp = np.zeros(basis.N, dtype=int)
        comp[bdofs.all("u^2")] = 1
        x[D] = np.where(comp[D] == 0, uv[0][D], uv[1][D])
        x = solve(*condense(K, f, x=x, D=D))
    return basis, x


def recover(basis, x, C: np.ndarray) -> dict[str, np.ndarray]:
    """Scalar P2 dof vectors of u, v and of the L2-projected stresses C.eps(u_h)."""
    (u, bu), (v, _) = basis.split(x)
    g = basis.interpolate(x).grad
    eps = (g[0, 0], g[1, 1], g[0, 1] + g[1, 0])
    sb = bu  # scalar P2 basis on the same mesh / quadrature
    out = {"u": u, "v": v}
    for i, k in enumerate(STRESS):
        out[k] = sb.project(sum(C[i, j] * eps[j] for j in range(3)))
    return out


# --------------------------------------------------------------------------- reference object


class FEReference:
    """P2 solution on a mesh; evaluate any field at arbitrary points."""

    def __init__(self, p, t, dofs: dict[str, np.ndarray], meta: dict):
        self.mesh = MeshTri(np.asarray(p, float), np.asarray(t, np.int64))
        self.sbasis = Basis(self.mesh, ElementTriP2(), intorder=4)
        self.dofs = {k: np.asarray(v) for k, v in dofs.items()}
        self.meta = meta

    @classmethod
    def load(cls, path: Path) -> "FEReference":
        d = np.load(path, allow_pickle=False)
        return cls(d["p"], d["t"], {k: d[k] for k in FIELDS}, json.loads(str(d["meta"])))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, p=self.mesh.p, t=self.mesh.t, meta=json.dumps(self.meta), **self.dofs)

    def __call__(self, xy: np.ndarray, fields=FIELDS) -> dict[str, np.ndarray]:
        xy = np.asarray(xy, float)
        # Points exactly on the outer edges: nudge inwards (element finder is strict there).
        q = xy.copy()
        x1 = self.mesh.p[0].max()
        y1 = self.mesh.p[1].max()
        q[:, 0] = np.clip(q[:, 0], 1e-12, x1 - 1e-12)
        q[:, 1] = np.clip(q[:, 1], 1e-12, y1 - 1e-12)
        P = self._probes(q)
        return {k: P @ self.dofs[k] for k in fields}

    def _probes(self, q: np.ndarray, k: int = 12, tol: float = 1e-9):
        """Like skfem's CellBasis.probes, but with a tolerant point location: among the k elements
        with the nearest centroids, take the one where the point is most inside (largest minimum
        barycentric coordinate); reject points outside every candidate by more than `tol`."""
        from scipy.sparse import coo_matrix
        from scipy.spatial import cKDTree

        mesh, b = self.mesh, self.sbasis
        if not hasattr(self, "_tree"):
            self._tree = cKDTree(mesh.p[:, mesh.t].mean(axis=1).T)
        _, cand = self._tree.query(q, k=min(k, mesh.t.shape[1]))
        P0, P1, P2 = (mesh.p[:, mesh.t[i, cand]] for i in range(3))  # (2, n, k)
        d1, d2, r = P1 - P0, P2 - P0, q.T[:, :, None] - P0
        det = d1[0] * d2[1] - d1[1] * d2[0]
        l1 = (r[0] * d2[1] - r[1] * d2[0]) / det
        l2 = (d1[0] * r[1] - d1[1] * r[0]) / det
        score = np.minimum(np.minimum(l1, l2), 1 - l1 - l2)
        best = score.argmax(axis=1)
        if (score[np.arange(len(q)), best] < -tol).any():
            raise ValueError("point outside the FE mesh")
        cells = cand[np.arange(len(q)), best]
        x = q.T
        pts = b.mapping.invF(x[:, :, np.newaxis], tind=cells)
        phis = np.array([b.elem.gbasis(b.mapping, pts, j, tind=cells)[0] for j in range(b.Nbfun)]).flatten()
        rows = np.tile(np.arange(x.shape[1]), b.Nbfun)
        cols = b.element_dofs[:, cells].flatten()
        return coo_matrix((phis, (rows, cols)), shape=(x.shape[1], b.N)).tocsr()

    def node_index(self, xy) -> int:
        return int(np.argmin(np.hypot(self.mesh.p[0] - xy[0], self.mesh.p[1] - xy[1])))

    def hole_nodes(self, R: float) -> np.ndarray:
        return np.flatnonzero(np.abs(np.hypot(*self.mesh.p) - R) < 1e-9 * max(R, 1))


def solve_hole(C: np.ndarray, W: float, H: float, R: float, h_hole: float, h_far: float, meta=None,
               growth: float = 0.25) -> FEReference:
    mesh = mesh_quarter_hole(W, H, R, h_hole, h_far, growth)
    basis, x = solve_elasticity(mesh, C, W, H)
    dofs = recover(basis, x, np.asarray(C, float))
    ref = FEReference(mesh.p, mesh.t, dofs, {})
    i0 = ref.node_index((0.0, R))
    # Scalar P2 nodal dofs of vertex i are dof i (vertices come first in skfem's numbering).
    hole = ref.hole_nodes(R)
    sxx = dofs["sxx"]
    ref.meta = {**(meta or {}), "W": W, "H": H, "R": R, "h_hole": h_hole, "h_far": h_far, "growth": growth,
                "n_nodes": int(mesh.p.shape[1]), "n_elements": int(mesh.t.shape[1]), "n_dofs": int(basis.N),
                "scf": float(sxx[i0]), "peak_sxx_hole": float(sxx[hole].max()),
                "peak_sxx_hole_angle_deg": float(np.degrees(np.arctan2(*ref.mesh.p[::-1, hole[np.argmax(sxx[hole])]]))),
                "peak_sxx_domain": float(sxx[: mesh.p.shape[1]].max()),
                "u_right_mean": float(np.mean(dofs["u"][np.flatnonzero(np.isclose(mesh.p[0], W))]))}
    return ref


def load_reference(path: Path, xy: torch.Tensor) -> dict[str, torch.Tensor]:
    """Reference fields (hatted) at the evaluation points, as (N,1) tensors."""
    if path is None:
        raise ValueError("hole problem needs --fe-ref (create it with: python run_plate_study.py fe)")
    ref = FEReference.load(Path(path))
    vals = ref(xy.detach().numpy())
    return {k: torch.as_tensor(v, dtype=torch.get_default_dtype()).reshape(-1, 1) for k, v in vals.items()}


# --------------------------------------------------------------------------- finite-width correction


def tan_fwc(kt_inf: float, d_over_W: float) -> float:
    """Tan (1988) finite-width correction for an orthotropic strip with a central circular hole:
    returns K_T (gross) = K_T_inf / FWC. Assumes a long strip (length >> width)."""
    lam = d_over_W
    a = 3 * (1 - lam) / (2 + (1 - lam) ** 3)
    M = math.sqrt((math.sqrt(1 - 8 * (a - 1)) - 1) / (2 * lam**2))
    ratio = a + 0.5 * (lam * M) ** 6 * (kt_inf - 3) * (1 - (lam * M) ** 2)
    return kt_inf / ratio


# --------------------------------------------------------------------------- PINN vs FE


def _polar(R0, R1, nr, nt):
    r = np.linspace(R0, R1, nr)
    th = np.linspace(0, np.pi / 2, nt)
    Rr, T = np.meshgrid(r, th, indexing="ij")
    return np.stack([(Rr * np.cos(T)).ravel(), (Rr * np.sin(T)).ravel()], 1), Rr, T


def scf_metrics(model, prob, fe_ref: Path, profiles_out: Path | None = None) -> dict:
    """SCF, peak hole stress, and errors in the hole region and along the hole edge / ligament."""
    ref = FEReference.load(Path(fe_ref))
    R, H = prob.meta["R"] / prob.meta["W"], prob.meta["H"] / prob.meta["W"]
    dt = torch.get_default_dtype()

    def pinn(xy):
        return {k: v.squeeze(1).numpy() for k, v in predict(model, torch.as_tensor(xy, dtype=dt), prob.C_field).items()}

    th = np.linspace(0, np.pi / 2, 721)
    edge = np.stack([R * np.cos(th), R * np.sin(th)], 1)
    lig = np.stack([np.zeros(401), np.linspace(R, H, 401)], 1)
    band, Rr, T = _polar(R, 2 * R, 81, 181)

    out = {"fe": {k: ref.meta[k] for k in ("scf", "peak_sxx_hole", "peak_sxx_hole_angle_deg", "h_hole", "n_dofs")}}
    prof = {"theta": th, "lig_y": lig[:, 1], "band_r": Rr, "band_t": T}
    for name, pts in (("edge", edge), ("lig", lig), ("band", band)):
        p, f = pinn(pts), ref(pts)
        for k in p:
            prof[f"{name}_pinn_{k}"] = p[k]
        for k in f:
            prof[f"{name}_fe_{k}"] = f[k]
    scf_pinn = float(pinn(np.array([[0.0, R]]))["sxx"][0])
    out["pinn"] = {"scf": scf_pinn, "peak_sxx_hole": float(prof["edge_pinn_sxx"].max()),
                   "peak_sxx_hole_angle_deg": float(np.degrees(th[np.argmax(prof["edge_pinn_sxx"])]))}
    if model.form == "mixed":
        out["pinn"]["scf_C"] = float(pinn(np.array([[0.0, R]]))["sxx_C"][0])
    out["scf_rel_err"] = abs(scf_pinn - ref.meta["scf"]) / ref.meta["scf"]
    t = lambda a: torch.as_tensor(a)  # noqa: E731
    out["hole_edge_rel_l2_sxx"] = rel_l2(t(prof["edge_pinn_sxx"]), t(prof["edge_fe_sxx"]))
    out["ligament_rel_l2_sxx"] = rel_l2(t(prof["lig_pinn_sxx"]), t(prof["lig_fe_sxx"]))
    out["near_hole_rel_l2"] = {k: rel_l2(t(prof[f"band_pinn_{k}"]), t(prof[f"band_fe_{k}"])) for k in FIELDS}
    if profiles_out is not None:
        np.savez_compressed(profiles_out, **prof)
    return {"scf": out}


# --------------------------------------------------------------------------- patch test


def patch_test(C: np.ndarray, h: float = 0.15, R: float = 0.0, seed_field=(0.7, -0.2, 0.3, -0.4)) -> dict[str, float]:
    """Prescribe an affine displacement on the whole boundary of an unstructured mesh;
    the FE solution must reproduce it exactly (and the stress must be constant)."""
    a, b, c, d = seed_field
    mesh = mesh_quarter_hole(1.0, 1.0, R, h, h)
    exact = lambda X: (a * X[0] + b * X[1], c * X[0] + d * X[1])  # noqa: E731
    basis, x = solve_elasticity(mesh, C, 1.0, 1.0, dirichlet=exact)
    dofs = recover(basis, x, np.asarray(C, float))
    loc = basis.split_bases()[0].doflocs
    ue, ve = exact(loc)
    s_exact = np.asarray(C, float) @ np.array([a, d, b + c])
    return {"u": float(np.abs(dofs["u"] - ue).max()), "v": float(np.abs(dofs["v"] - ve).max()),
            **{k: float(np.abs(dofs[k] - s_exact[i]).max()) for i, k in enumerate(STRESS)}}
