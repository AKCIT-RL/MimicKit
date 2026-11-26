"""Explicit joint PD with Coulomb friction, the actuator model of Booster Gym
(envs/t1.py step(): friction = min(dof_friction, |tau|) * sign(tau); the
result is clipped at the torque limit). Kept free of isaacgym so it can be
unit-tested on the CPU.
"""

import torch


def pd_explicit_torque(kp, kd, tar_dof, dof_pos, dof_vel, friction=None):
    """kp*(tar - q) - kd*qd, minus a Coulomb friction that opposes the drive.

    friction None or all zero returns the plain PD (bit-identical). The friction
    term never reverses the torque: it removes min(friction, |tau|) in the
    direction of tau, so a drive weaker than the friction yields exactly 0.
    Clipping at the torque limit is the caller's (the engine clips every
    actuation torque, with or without friction).
    """
    torque = kp * (tar_dof - dof_pos) - kd * dof_vel
    if (friction is None):
        return torque
    fr = torch.minimum(friction, torch.abs(torque)) * torch.sign(torque)
    return torque - fr


def motor_torque_limit(torque, dof_vel, torque_lim, vmax):
    """Per-dof torque limit of a motor with a linear torque-speed curve (n2k C5, 2026-11-26).

    Full torque_lim at rest, none at |dof_vel| = vmax when the torque drives the motion (same sign as the velocity);
    a braking torque (opposite sign) keeps the full limit. vmax = inf leaves torque_lim unchanged (bit-identical).
    Real T1 motors lose torque with speed (velocity limits in the official Booster URDF); the plain clip at a constant
    limit lets a policy lean on full torque at any speed.
    """
    cap = torque_lim * torch.clamp(1.0 - torch.abs(dof_vel) / vmax, min=0.0, max=1.0)
    assisting = (torch.sign(torque) * torch.sign(dof_vel)) > 0
    return torch.where(assisting, cap, torque_lim)
