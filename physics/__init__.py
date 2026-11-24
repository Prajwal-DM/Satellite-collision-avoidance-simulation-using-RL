"""
Physics Core Package for High-Precision Orbital Dynamics, Reference Frames, and Integrators.
"""

from physics.constants import (
    MU_EARTH,
    R_EARTH,
    J2_EARTH,
    G0,
    OMEGA_EARTH,
    ASTRONOMICAL_UNIT,
)
from physics.frames import (
    eci_to_lvlh_dcm,
    lvlh_to_eci_dcm,
    eci_to_lvlh,
    lvlh_to_eci,
    rotate_covariance_eci_to_lvlh,
    b_plane_basis,
    project_to_b_plane,
    cartesian_to_spherical,
)
from physics.gravity import (
    point_mass_acceleration,
    point_mass_gravity_gradient,
    j2_perturbation_acceleration,
    total_gravitational_acceleration,
    specific_orbital_energy,
    specific_angular_momentum,
    laplace_runge_lenz_vector,
)
from physics.perturbations import (
    atmospheric_density,
    atmospheric_drag_acceleration,
    solar_radiation_pressure_acceleration,
)
from physics.thruster import ThrusterModel
from physics.relative_motion import (
    cw_state_transition_matrix,
    cw_propagate,
    ya_state_transition_matrix,
)
from physics.integrators import (
    integrate_orbit_adaptive,
    create_tca_event,
    create_collision_event,
    Yoshida4thSymplecticIntegrator,
)
from physics.system_propagator import (
    SystemPropagator,
    PropagationSnapshot,
)
