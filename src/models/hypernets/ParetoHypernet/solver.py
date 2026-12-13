from abc import abstractmethod

import numpy as np
from scipy.optimize import linprog
import torch

"""Implementation of Pareto HyperNetworks with:
1. Linear scalarization
3. EPO


EPO code from: https://github.com/dbmptr/EPOSearch
"""


class Solver:
    def __init__(self, n_tasks):
        super().__init__()
        self.n_tasks = n_tasks

    @abstractmethod
    def get_weighted_loss(self, losses, ray, parameters=None, **kwargs):
        pass

    def __call__(self, losses, ray, parameters, **kwargs):
        return self.get_weighted_loss(losses, ray, parameters, **kwargs)


class LinearScalarizationSolver(Solver):
    """For LS we use the preference ray to weigh the losses"""

    def __init__(self, n_tasks):
        super().__init__(n_tasks)

    def get_weighted_loss(self, losses, ray, parameters=None, **kwargs):
        return (losses * ray).sum()


class EPOSolver(Solver):
    """Wrapper over EPO"""

    def __init__(self, n_tasks, n_params):
        super().__init__(n_tasks)
        self.solver = EPO(n_tasks=n_tasks, n_params=n_params)

    def get_weighted_loss(self, losses, ray, parameters=None, **kwargs):
        assert parameters is not None
        return self.solver.get_weighted_loss(losses, ray, parameters)


class EPO:
    def __init__(self, n_tasks, n_params):
        self.n_tasks = n_tasks
        self.n_params = n_params

    def __call__(self, losses, ray, parameters):
        return self.get_weighted_loss(losses, ray, parameters)

    @staticmethod
    def _flattening(grad):
        return torch.cat(tuple(g.reshape(-1) for g in grad), dim=0)

    def get_weighted_loss(self, losses, ray, parameters):
        params = tuple(parameters)
        ray_np = ray.detach().cpu().numpy()
        lp = ExactParetoLP(m=self.n_tasks, n=self.n_params, r=ray_np)

        grads = []
        for loss in losses:
            g = torch.autograd.grad(loss, params, retain_graph=True)
            flat_grad = self._flattening(g)
            grads.append(flat_grad.data)

        G = torch.stack(grads)
        GG_T = (G @ G.T).detach().cpu().numpy()

        numpy_losses = losses.detach().cpu().numpy()

        try:
            alpha = lp.get_alpha(numpy_losses, G=GG_T, C=True)
        except Exception as excep:
            print(excep)
            alpha = None

        if alpha is None:  # Fallback to preference ray if LP fails
            alpha = (ray / ray.sum()).detach().cpu().numpy()

        alpha = np.asarray(alpha, dtype=np.float64) * self.n_tasks
        alpha = torch.from_numpy(alpha).to(device=losses.device, dtype=losses.dtype)

        weighted_loss = torch.sum(losses * alpha)
        return weighted_loss


class ExactParetoLP(object):
    """modifications of the code in https://github.com/dbmptr/EPOSearch"""

    def __init__(self, m, n, r, eps=1e-4):
        self.m = m
        self.n = n
        self.r = np.asarray(r, dtype=np.float64)
        self.eps = eps
        self.last_move = None
        self._A_eq = np.ones((1, m), dtype=np.float64)
        self._b_eq = np.array([1.0], dtype=np.float64)
        self._bounds = (0.0, None)

        self.gamma = 0  # Stores the latest Optimum value of the LP problem
        self.mu_rl = 0  # Stores the latest non-uniformity

    def get_alpha(self, l, G, r=None, C=False, relax=False):
        r = self.r if r is None else np.asarray(r, dtype=np.float64)
        assert len(l) == len(G) == len(r) == self.m, "length != m"
        rl, self.mu_rl, a = adjustments(l, r)
        G_arr = np.asarray(G, dtype=np.float64)
        C_mat = G_arr if C else G_arr @ G_arr.T
        Ca = C_mat @ a

        if self.mu_rl > self.eps:
            J = Ca > 0
            if np.any(J):
                J_star_idx = np.where(rl == np.max(rl))[0]
                rhs = Ca.copy()
                rhs[J] = -np.inf  # Not efficient; but works.
                rhs[J_star_idx] = 0.0
            else:
                rhs = np.zeros_like(Ca)

            active = np.isfinite(rhs)
            if np.any(active):
                A_ub = -C_mat[active]
                b_ub = -rhs[active]
            else:
                A_ub, b_ub = None, None

            res = linprog(
                c=-Ca,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=self._A_eq,
                b_eq=self._b_eq,
                bounds=self._bounds,
                method="highs",
            )
            self.last_move = "bal"
        else:
            c = -C_mat.sum(axis=1)
            if relax:
                A_ub = -C_mat
                b_ub = np.zeros(self.m, dtype=np.float64)
            else:
                # alpha @ Ca >= -max(-max(Ca), 0) <=> -Ca @ alpha <= max(-max(Ca), 0)
                A_ub = np.vstack([-C_mat, -Ca[None, :]])
                b_ub = np.concatenate(
                    [np.zeros(self.m, dtype=np.float64), [max(-float(np.max(Ca)), 0.0)]]
                )

            res = linprog(
                c=c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=self._A_eq,
                b_eq=self._b_eq,
                bounds=self._bounds,
                method="highs",
            )
            self.last_move = "dom"

        if res.success and res.x is not None:
            self.gamma = float(-res.fun)
            return res.x
        self.gamma = None
        return None


def mu(rl, normed=False):
    rl = np.asarray(rl, dtype=np.float64)
    if np.any(rl < 0):
        raise ValueError(f"rl<0 \n rl={rl}")
    m = len(rl)
    if normed:
        l_hat = rl
    else:
        rl_sum = rl.sum()
        l_hat = rl / rl_sum if rl_sum > 0 else np.full(m, 1.0 / m, dtype=np.float64)
    eps = np.finfo(np.float64).eps
    l_hat = l_hat[l_hat > eps]
    return float(np.sum(l_hat * np.log(l_hat * m)))


def adjustments(l, r=1):
    l_arr = np.asarray(l, dtype=np.float64)
    r_arr = np.asarray(r, dtype=np.float64)
    m = len(l_arr)
    rl = r_arr * l_arr
    rl_sum = rl.sum()
    l_hat = rl / rl_sum if rl_sum > 0 else np.full(m, 1.0 / m, dtype=np.float64)
    mu_rl = mu(l_hat, normed=True)
    eps = np.finfo(np.float64).eps
    a = r_arr * (np.log(np.maximum(l_hat, eps) * m) - mu_rl)
    return rl, mu_rl, a
