"""
Numerical Integrators for Orbital Mechanics:
1. High-order Adaptive Integrator (DOP853 / RK45) with TCA and Collision Event Detection.
2. Symplectic 4th-order Yoshida Integrator for Conservative Long-Duration Hamiltonian Validation.

All units SI:
- Time: s
- Position: m
- Velocity: m/s
- Acceleration: m/s^2
"""

from typing import Callable, Dict, List, Optional, Tuple, Union
import numpy as np
from scipy.integrate import solve_ivp


class OrbitalPropagationResult:
    """Container for orbital integration output."""

    def __init__(
        self,
        t: np.ndarray,
        y: np.ndarray,
        t_events: Optional[List[np.ndarray]] = None,
        y_events: Optional[List[np.ndarray]] = None,
        sol_dense: Optional[Callable[[Union[float, np.ndarray]], np.ndarray]] = None,
        tca_time: Optional[float] = None,
        tca_miss_distance: Optional[float] = None,
        collision_detected: bool = False,
        status: int = 0,
        message: str = "",
    ):
        self.t = t  # Time grid [s], shape (N,)
        self.y = y  # State trajectories [m, m/s], shape (dim, N)
        self.t_events = t_events or []
        self.y_events = y_events or []
        self.sol_dense = sol_dense
        self.tca_time = tca_time  # Exact time of closest approach [s]
        self.tca_miss_distance = tca_miss_distance  # Minimum separation at TCA [m]
        self.collision_detected = collision_detected
        self.status = status
        self.message = message


def integrate_orbit_adaptive(
    deriv_fn: Callable[[float, np.ndarray], np.ndarray],
    t_span: Tuple[float, float],
    y0: np.ndarray,
    method: str = "DOP853",
    rtol: float = 1e-11,
    atol: float = 1e-12,
    max_step: float = 60.0,
    dense_output: bool = True,
    events: Optional[List[Callable]] = None,
) -> OrbitalPropagationResult:
    """
    Integrates orbital equations of motion using adaptive high-order Runge-Kutta.

    Default method DOP853 (8th-order Dormand-Prince with dense output) delivers
    sub-millimeter precision over multiple orbits in LEO.

    Args:
        deriv_fn: System derivative function dy/dt = f(t, y)
        t_span: (t_start, t_end) in seconds
        y0: Initial state vector [m, m/s], shape (N,)
        method: Integration method ('DOP853', 'RK45', or 'Radau')
        rtol: Relative error tolerance
        atol: Absolute error tolerance
        max_step: Maximum allowable integration step [s]
        dense_output: Whether to compute continuous polynomial interpolant
        events: List of event callables for root-finding

    Returns:
        OrbitalPropagationResult object containing trajectory history and event info.
    """
    sol = solve_ivp(
        deriv_fn,
        t_span,
        y0,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        dense_output=dense_output,
        events=events,
    )

    return OrbitalPropagationResult(
        t=sol.t,
        y=sol.y,
        t_events=sol.t_events,
        y_events=sol.y_events,
        sol_dense=sol.sol if dense_output else None,
        status=sol.status,
        message=sol.message,
    )


def create_tca_event(
    idx_sat_pos: slice = slice(0, 3),
    idx_sat_vel: slice = slice(3, 6),
    idx_target_pos: slice = slice(6, 9),
    idx_target_vel: slice = slice(9, 12),
) -> Callable[[float, np.ndarray], float]:
    """
    Creates an event function for Time of Closest Approach (TCA).

    TCA occurs when the relative range rate d(rho)/dt = 0:
        f(t, y) = (r_target - r_sat) . (v_target - v_sat) = 0
    with direction = +1 (transition from approaching to receding).
    """

    def tca_event(t: float, y: np.ndarray) -> float:
        r_rel = y[idx_target_pos] - y[idx_sat_pos]
        v_rel = y[idx_target_vel] - y[idx_sat_vel]
        return float(np.dot(r_rel, v_rel))

    tca_event.direction = 1.0  # Zero crossing from negative to positive
    tca_event.terminal = False  # Keep propagating past TCA to record aftermath
    return tca_event


def create_collision_event(
    collision_radius_m: float,
    idx_sat_pos: slice = slice(0, 3),
    idx_target_pos: slice = slice(7, 10),
) -> Callable[[float, np.ndarray], float]:
    """
    Creates a terminal collision event function:
        f(t, y) = ||r_target - r_sat|| - collision_radius_m = 0
    """

    def collision_event(t: float, y: np.ndarray) -> float:
        r_rel = y[idx_target_pos] - y[idx_sat_pos]
        dist = float(np.linalg.norm(r_rel))
        return dist - collision_radius_m

    collision_event.direction = -1.0  # Penetrating into collision sphere
    collision_event.terminal = True  # Stop simulation upon physical collision
    return collision_event


class Yoshida4thSymplecticIntegrator:
    """
    4th-Order Symplectic Integrator (Yoshida, 1990) for Conservative Orbital Dynamics.

    Symplectic integrators preserve the symplectic 2-form dp ^ dq of Hamiltonian mechanics.
    Energy error is strictly bounded and oscillates without secular dissipation over
    arbitrarily long integration times.

    Equations:
        H(q, p) = 0.5 * p^T * p + V(q)
        q_dot = p
        p_dot = a(q) = -grad(V)

    Coefficients (Yoshida 1990):
        w1 = 1.0 / (2.0 - 2.0^(1/3))
        w0 = - 2.0^(1/3) / (2.0 - 2.0^(1/3))
    """

    def __init__(self, acc_fn: Callable[[np.ndarray], np.ndarray]):
        """
        Args:
            acc_fn: Purely position-dependent acceleration function a(q) [m / s^2]
        """
        self.acc_fn = acc_fn

        # Yoshida constants
        two_to_one_third = 2.0 ** (1.0 / 3.0)
        w1 = 1.0 / (2.0 - two_to_one_third)
        w0 = -two_to_one_third / (2.0 - two_to_one_third)

        self.c = np.array([w1 / 2.0, (w0 + w1) / 2.0, (w0 + w1) / 2.0, w1 / 2.0])
        self.d = np.array([w1, w0, w1])

    def step(
        self,
        q: np.ndarray,
        p: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advances position q and velocity p by one fixed timestep dt.

        Args:
            q: Position vector [m], shape (3,)
            p: Velocity vector [m/s], shape (3,)
            dt: Timestep [s]

        Returns:
            q_next, p_next
        """
        q_curr = q.copy()
        p_curr = p.copy()

        # Sub-step 1
        q_curr += self.c[0] * p_curr * dt
        p_curr += self.d[0] * self.acc_fn(q_curr) * dt

        # Sub-step 2
        q_curr += self.c[1] * p_curr * dt
        p_curr += self.d[1] * self.acc_fn(q_curr) * dt

        # Sub-step 3
        q_curr += self.c[2] * p_curr * dt
        p_curr += self.d[2] * self.acc_fn(q_curr) * dt

        # Sub-step 4
        q_curr += self.c[3] * p_curr * dt

        return q_curr, p_curr

    def integrate(
        self,
        q0: np.ndarray,
        p0: np.ndarray,
        t_span: Tuple[float, float],
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Integrates conservative dynamics over t_span with fixed timestep dt.

        Returns:
            t_grid: 1D array of times [s]
            q_traj: 2D array of positions [m], shape (N, 3)
            p_traj: 2D array of velocities [m/s], shape (N, 3)
        """
        t_start, t_end = t_span
        n_steps = int(np.ceil((t_end - t_start) / dt))
        dt = (t_end - t_start) / n_steps

        t_grid = np.linspace(t_start, t_end, n_steps + 1)
        q_traj = np.zeros((n_steps + 1, len(q0)))
        p_traj = np.zeros((n_steps + 1, len(p0)))

        q_traj[0] = q0
        p_traj[0] = p0

        q_curr = q0.copy()
        p_curr = p0.copy()

        for i in range(n_steps):
            q_curr, p_curr = self.step(q_curr, p_curr, dt)
            q_traj[i + 1] = q_curr
            p_traj[i + 1] = p_curr

        return t_grid, q_traj, p_traj
