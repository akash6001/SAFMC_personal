"""2D pose-graph optimisation by Gauss-Newton (Grisetti et al., 2010 tutorial).

Edges carry per-axis information (modification 3 in the UREx report: odometry
sigma 8 cm / 0.1 deg, ICP 3 cm / 3 deg) so the heading follows PX4 and ICP corrects
position. Unary "anchor" factors support inter-drone constraints.
"""
from __future__ import annotations

import math

import numpy as np

from .. import geometry as G


def info_matrix(sxy, syaw_rad):
    return np.diag([1 / sxy ** 2, 1 / sxy ** 2, 1 / syaw_rad ** 2])


class PoseGraph:
    def __init__(self):
        self.x = []        # estimates (3,)
        self.raw = []      # raw odometry poses (3,)
        self.edges = []    # (i, j, z(3), Omega(3x3), kind)
        self.unary = []    # (i, z(3), Omega)

    def __len__(self):
        return len(self.x)

    def add_node(self, est, raw):
        self.x.append(np.array(est, float))
        self.raw.append(np.array(raw, float))
        return len(self.x) - 1

    def add_edge(self, i, j, z, Om, kind):
        self.edges.append((i, j, np.array(z, float), Om, kind))

    def add_unary(self, i, z, Om):
        self.unary.append((i, np.array(z, float), Om))

    def optimise(self, iters=3):
        N = len(self.x)
        if N < 2 or not self.edges:
            return np.array(self.x)
        X = np.array(self.x)
        E = self.edges
        I = np.array([e[0] for e in E])
        J = np.array([e[1] for e in E])
        Z = np.array([e[2] for e in E])
        Om = np.array([e[3] for e in E])
        for _ in range(iters):
            H = np.zeros((3 * N, 3 * N))
            b = np.zeros(3 * N)
            xi, xj = X[I], X[J]
            ci, si = np.cos(xi[:, 2]), np.sin(xi[:, 2])
            cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
            dt = xj[:, :2] - xi[:, :2]
            # R_i^T dt
            rt = np.column_stack([ci * dt[:, 0] + si * dt[:, 1], -si * dt[:, 0] + ci * dt[:, 1]])
            d = rt - Z[:, :2]
            e = np.column_stack([cz * d[:, 0] + sz * d[:, 1], -sz * d[:, 0] + cz * d[:, 1],
                                 G.wrap(xj[:, 2] - xi[:, 2] - Z[:, 2])])
            # Jacobians
            # Rz^T Ri^T
            RzRi = np.empty((len(E), 2, 2))
            # Ri^T = [[ci, si],[-si, ci]]; Rz^T = [[cz, sz],[-sz, cz]]
            RzRi[:, 0, 0] = cz * ci - sz * si
            RzRi[:, 0, 1] = cz * si + sz * ci
            RzRi[:, 1, 0] = -sz * ci - cz * si
            RzRi[:, 1, 1] = -sz * si + cz * ci
            # d(Ri^T)/dth dt = [-si dt0 + ci dt1, -ci dt0 - si dt1]
            dRt = np.column_stack([-si * dt[:, 0] + ci * dt[:, 1], -ci * dt[:, 0] - si * dt[:, 1]])
            dth = np.column_stack([cz * dRt[:, 0] + sz * dRt[:, 1], -sz * dRt[:, 0] + cz * dRt[:, 1]])
            A = np.zeros((len(E), 3, 3))
            B = np.zeros((len(E), 3, 3))
            A[:, :2, :2] = -RzRi
            A[:, :2, 2] = dth
            A[:, 2, 2] = -1
            B[:, :2, :2] = RzRi
            B[:, 2, 2] = 1
            AtO = np.einsum("eki,ekl->eil", A, Om)
            BtO = np.einsum("eki,ekl->eil", B, Om)
            Hii = np.einsum("eil,elj->eij", AtO, A)
            Hij = np.einsum("eil,elj->eij", AtO, B)
            Hjj = np.einsum("eil,elj->eij", BtO, B)
            bi = np.einsum("eil,el->ei", AtO, e)
            bj = np.einsum("eil,el->ei", BtO, e)
            for k in range(len(E)):
                a, c_ = 3 * I[k], 3 * J[k]
                H[a:a + 3, a:a + 3] += Hii[k]
                H[a:a + 3, c_:c_ + 3] += Hij[k]
                H[c_:c_ + 3, a:a + 3] += Hij[k].T
                H[c_:c_ + 3, c_:c_ + 3] += Hjj[k]
                b[a:a + 3] += bi[k]
                b[c_:c_ + 3] += bj[k]
            for (i, z, O) in self.unary:
                ei = X[i] - z
                ei[2] = G.wrap(ei[2])
                a = 3 * i
                H[a:a + 3, a:a + 3] += O
                b[a:a + 3] += O @ ei
            H[0:3, 0:3] += np.eye(3) * 1e8      # gauge: first pose fixed
            try:
                dx = -np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            X = X + dx.reshape(N, 3)
            X[:, 2] = G.wrap(X[:, 2])
        return X

    def commit(self, X):
        self.x = [np.array(r) for r in X]
