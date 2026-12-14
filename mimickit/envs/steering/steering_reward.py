"""Regularization rewards for the steering task (arXiv:2511.03996, Table 4).

Pure torch, batch-first, no simulator state, so each term can be asserted on
its own in CPU tests.

Only the rows of Table 4 that apply to steering land here. What is deliberately
absent:

  Stagnation   the paper penalizes standing still (-100 after 1 s nearly
               motionless) because its robot must always chase the ball.
               Steering is commanded to stop, so copying that term would fight
               the task. Not implemented, on purpose.

  Arm action   Table 4 has action-rate terms for the HEAD (-15) and the LEGS
  rate         (-1) and none for the arms. Not adding one is a decision, not an
               oversight: the arm behaviour the campaign targets is covered by
               the collision term instead.

The paper gives a description and a weight per row, never a formula, so every
functional form below is a choice. Each one says which choice it made and what
the alternative would have cost, because the weight only means something
against the shape it multiplies.

A weight is also not transferable on its own: what sets the strength of a term
is weight x the raw value it multiplies, against a steering task reward of
order 1. foot_proximity came in at the paper's -5 and measured -0.0125/step,
1.5% of the task reward -- nearly inert. Every term here is measured raw before
a weight is chosen.

Deliberately independent from envs/soccer_util.py, which belongs to the soccer
track, even though the arithmetic of three of these is the same. A change made
there must not silently alter a run made here.
"""

import math

import torch


@torch.jit.script
def compute_foot_proximity_penalty(left_foot_pos, right_foot_pos, min_dist):
    # type: (Tensor, Tensor, float) -> Tensor
    """Positive magnitude when the feet are closer than min_dist (planar).

    Zero once the feet are at least min_dist apart, so it is a one-sided
    penalty: it pushes the stance open and then stops acting. Paper weight -5.
    """
    d = torch.linalg.norm(left_foot_pos[..., 0:2] - right_foot_pos[..., 0:2], dim=-1)
    return torch.clamp_min(min_dist - d, 0.0)


@torch.jit.script
def compute_action_rate_penalty(action, prev_action):
    # type: (Tensor, Tensor) -> Tensor
    """Sum of squared per-step action changes over whatever DOFs are passed in.

    The caller slices the group (head / leg) before calling, so which joints
    count is an env concern and this stays an operator that can be asserted on
    its own. Paper weights: head -15, legs -1.

    QUADRATIC, not |.|: the target is a spasm, which is rare and large, not the
    dither of a normal gait. A square punishes the rare event super-linearly
    and leaves small motion nearly free. L1 does the opposite -- its derivative
    is constant, so moving 0.01 rad costs proportionally as much as moving
    0.5 rad, which rewards saving up movement into fewer, bigger steps.

    SUMMED over DOFs, not averaged. The paper's 15:1 ratio between head (2 DOFs)
    and legs (12 DOFs) was set on this same robot against unnormalized sums.
    Averaging would turn the effective ratio into 15*(12/2):1 = 90:1, and the
    weights would no longer be the paper's.

    FIRST difference, not second. A one-step oscillation a -> -a -> a already
    scores 4a^2 here; jerk is not needed to see it, and it is logged as a
    diagnostic instead of being paid for twice.

    CALLER BEWARE: with `zero_center_action`, our action is an ABSOLUTE joint
    target in radians, so this comes out in rad^2. If the paper's action is a
    scaled offset, its weight is in different units and cannot be copied
    without converting -- which is why the raw value is measured first.
    """
    return torch.sum(torch.square(action - prev_action), dim=-1)


@torch.jit.script
def compute_joint_limit_penalty(dof_pos, soft_low, soft_high):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """One-sided linear excursion past the soft limits, summed over the DOFs.

    Exactly zero strictly inside [soft_low, soft_high]: this is a guard band,
    not a posture prior, so it has to stop acting once the joint is safe.
    soft_low/soft_high broadcast over the batch: [D] or [N, D]. Paper weight
    -100.

    LINEAR, not quadratic. The physics engine already enforces the asset's
    joint limits, so a real excursion is on the order of 1e-3 rad; squared that
    is 1e-6 and no weight rescues it. Linear keeps a usable gradient at the
    edge, which is the only place the term is supposed to act.

    ANY guard band fights the demonstrations, so the caller's default margin is
    0 and the band is opt-in. Measured over the 16 motions of
    dataset_t1_locomotion_wrturn, the knee (asset range [0, 2.145]) has
    min 0.0000, p01 0.0000, p05 0.0435, median 0.4513 rad -- it sits at the
    hard lower limit for part of every stride. Fraction of reference frames a
    band would penalize:

        ratio 0.9 around the midpoint   10.36%   (soft floor 0.107 rad)
        absolute margin 0.05 rad         5.54%
        absolute margin 0.02 rad         2.65%
        margin 0                         0%

    A nonzero margin therefore penalizes exactly the pose the AMP discriminator
    is paying the policy to reproduce. If a band is ever wanted it must be an
    ABSOLUTE margin in radians, never a ratio around the midpoint: the knee
    range is one-sided, so a ratio puts its floor at 0.107 rad and punishes a
    normally extended knee hardest.

    With margin 0 this measures genuine excursion past the hard limit, which
    the physics engine already clamps -- so it may well read ~0 and be inert.
    That is a measurement to make, not a reason to widen the band: the quantity
    that actually saturates is the COMMANDED target, which nothing clamps.
    """
    below = torch.clamp_min(soft_low - dof_pos, 0.0)
    above = torch.clamp_min(dof_pos - soft_high, 0.0)
    return torch.sum(below + above, dim=-1)


@torch.jit.script
def compute_base_accel_penalty(root_vel, prev_root_vel, dt):
    # type: (Tensor, Tensor, float) -> Tensor
    """Squared magnitude of the base linear acceleration, in (m/s^2)^2.

    Paper weight -0.001. 3D on purpose: the z component is what penalizes a
    bouncing gait, and dropping it would leave half the term's job undone.
    Not normalized per axis -- the weight multiplies a sum of three.

    dt is the CONTROL step, so prev_root_vel has to be the velocity captured in
    _pre_physics_step of this same step. It must also be re-seeded on reset:
    the character is teleported to a motion frame, so a stale value makes the
    first step of every episode pay |v_new - v_old| / dt, which at 2.5 m/s and
    dt = 1/30 is ~5600 -- a constant bias indistinguishable from the term
    working.

    Scales with control frequency: the same velocity step at 50 Hz scores
    (50/30)^2 = 2.8x what it scores at 30 Hz. A weight tuned at one frequency
    is silently wrong at the other.
    """
    accel = (root_vel - prev_root_vel) / dt
    return torch.sum(torch.square(accel), dim=-1)


@torch.jit.script
def compute_collision_penalty(contact_forces, body_ids, force_thresh):
    # type: (Tensor, Tensor, float) -> Tensor
    """1.0 on any step where a non-exempt body carries contact force, else 0.

    contact_forces: [N, B, 3] NET cartesian force per body, newtons, world
    frame. body_ids: [K], the bodies that must not touch anything. Paper weight
    -100, described as "collision on body parts except the feet".

    BINARY, not force-proportional and not counted per body. A contact impulse
    spikes to kilonewtons for one step, so a magnitude-weighted term has
    unbounded variance and a single graze can outweigh an entire episode. And
    because these are NET forces, both sides of a self-contact register, so
    summing over bodies double-counts every pair -- at -100 an arm touching
    torso and hip would cost -300, worse than falling over. The -100 reads as a
    constant per event.

    Use the RAW contact forces here, never the engine's ground-filtered ones:
    those zero every body above ground_contact_height (0.3 m), which is exactly
    where an arm-into-hip contact lives.
    """
    f = contact_forces.index_select(-2, body_ids)
    mag = torch.linalg.norm(f, dim=-1)
    return torch.any(mag > force_thresh, dim=-1).to(contact_forces.dtype)


@torch.jit.script
def compute_collision_count(contact_forces, body_ids, force_thresh):
    # type: (Tensor, Tensor, float) -> Tensor
    """Diagnostic twin of compute_collision_penalty: HOW MANY bodies are in
    contact.

    Not a reward. It exists because the binary term cannot distinguish "fires
    on every step because a real event is constant" from "fires on every step
    because two adjacent collision primitives permanently interpenetrate". A
    count pinned near K is the signature of the second, and without it that
    failure looks like a term that is simply always on.
    """
    f = contact_forces.index_select(-2, body_ids)
    mag = torch.linalg.norm(f, dim=-1)
    return torch.sum((mag > force_thresh).to(contact_forces.dtype), dim=-1)


# ----------------------------------------------------------------------------
# Gait terms from Booster Gym (arXiv 2506.15132, the framework the paper cites as
# [45]; booster_gym/envs/t1.py). NOT in the paper's own reward table, whose only
# foot term is foot proximity: these are adopted for two symptoms seen on the
# real robot (a dragging foot; the foot turning inward above ~0.8 m/s), not for
# fidelity. Booster Gym's weights do not transfer -- its stream is single and
# clipped positive -- so every term is measured raw before a weight is chosen.
# Foot order everywhere: index 0 = left, 1 = right.
# ----------------------------------------------------------------------------


@torch.jit.script
def wrap_to_pi(x):
    # type: (Tensor) -> Tensor
    return torch.remainder(x + math.pi, 2.0 * math.pi) - math.pi


@torch.jit.script
def compute_feet_slip_penalty(contact_vel_xy, contact):
    # type: (Tensor, Tensor) -> Tensor
    """Sum over feet of the squared planar contact-point speed while in contact.

    contact_vel_xy [N, F, 2] (steering_util.compute_sole_contact_state),
    contact [N, F] bool. Booster Gym _reward_feet_slip, weight -0.1, with two
    deliberate differences:

      POINT    the lowest box corner, not the body origin. Booster Gym
               differences the origin, which during the heel-to-toe roll moves
               with the toe planted -- measured on our policies as up to
               1.7 m/s of slip that is not there. Penalizing that would punish
               the roll, not the drag.
      PLANAR   x and y only. A foot dragging is a foot moving ALONG the ground;
               the vertical speed at touchdown and liftoff is the step itself.

    The contact rule is Booster Gym's: geometric, the sole within 1 cm of the
    ground (it tests four sole corners against 0.01 m; this tests the lowest of
    the eight box corners, the same quantity). A foot grazing the ground in
    mid-swing is exactly "in contact and moving", so it pays here.
    """
    speed_sq = torch.sum(torch.square(contact_vel_xy), dim=-1)
    return torch.sum(speed_sq * contact.to(speed_sq.dtype), dim=-1)


@torch.jit.script
def compute_feet_spin_penalty(foot_ang_vel_z, contact):
    # type: (Tensor, Tensor) -> Tensor
    """Sum over feet of the squared world yaw rate while in contact.

    foot_ang_vel_z [N, F] world z angular velocity of each foot body,
    contact [N, F] bool. A planted foot twisting about the vertical (the sole
    pivoting on the ground) is what this pays; the slip term above sees the
    lowest corner, which a pivot about that corner leaves at rest. A foot
    turning in the air (swing) pays nothing.
    """
    spin_sq = torch.square(foot_ang_vel_z)
    return torch.sum(spin_sq * contact.to(spin_sq.dtype), dim=-1)


@torch.jit.script
def compute_feet_yaw_diff_penalty(foot_yaw):
    # type: (Tensor) -> Tensor
    """(yaw_right - yaw_left)^2, wrapped. Booster Gym _reward_feet_yaw_diff, -1.

    foot_yaw [N, 2] world yaw of each foot. Zero when the feet are parallel,
    whatever their common heading. A symmetric toe-in (both points inward)
    makes the feet NON-parallel, so it scores here -- unlike feet_yaw_mean,
    which averages the two feet and cancels it out.
    """
    return torch.square(wrap_to_pi(foot_yaw[..., 1] - foot_yaw[..., 0]))


@torch.jit.script
def compute_feet_yaw_mean_penalty(base_yaw, foot_yaw):
    # type: (Tensor, Tensor) -> Tensor
    """(base_yaw - mean foot yaw)^2, wrapped. Booster Gym _reward_feet_yaw_mean.

    Measured only, not trained: it is blind to a symmetric toe-in (the mean of
    +a and -a is 0), and what it does see -- the torso twisting against the
    feet -- is the per-step hip yaw the reference motions themselves contain.
    The +pi branch is Booster Gym's, for feet whose yaws straddle the wrap.
    """
    straddle = torch.abs(foot_yaw[..., 1] - foot_yaw[..., 0]) > math.pi
    mean = foot_yaw.mean(dim=-1) + math.pi * straddle.to(foot_yaw.dtype)
    return torch.square(wrap_to_pi(base_yaw - mean))


@torch.jit.script
def compute_feet_roll_penalty(foot_roll):
    # type: (Tensor) -> Tensor
    """Sum of squared foot roll. Booster Gym _reward_feet_roll. Measured only."""
    return torch.sum(torch.square(foot_roll), dim=-1)


@torch.jit.script
def compute_feet_lateral_distance(base_yaw, left_pos, right_pos):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """Lateral (sideways) separation of the feet in the base heading frame, m.

    Booster Gym's formula. Unlike the planar Euclidean distance that
    foot_proximity uses, this ignores how far one foot is AHEAD of the other,
    so a long stride cannot satisfy it with the feet on one line.
    """
    dx = right_pos[..., 0] - left_pos[..., 0]
    dy = right_pos[..., 1] - left_pos[..., 1]
    return torch.abs(torch.cos(base_yaw) * dy - torch.sin(base_yaw) * dx)


@torch.jit.script
def compute_feet_lateral_distance_penalty(base_yaw, left_pos, right_pos, ref, cap):
    # type: (Tensor, Tensor, Tensor, float, float) -> Tensor
    """clip(ref - lateral separation, 0, cap). Booster Gym _reward_feet_distance
    (ref 0.2 m, cap 0.1 m, weight -1). One-sided: zero once the feet are ref
    apart sideways. Added ON TOP of foot_proximity (decision 2026-10-01), whose
    Euclidean distance a long stride satisfies by fore-aft separation alone."""
    d = compute_feet_lateral_distance(base_yaw, left_pos, right_pos)
    return torch.clamp(ref - d, min=0.0, max=cap)


@torch.jit.script
def compute_feet_swing_reward(phase, freq, contact, swing_period):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Booster Gym _reward_feet_swing (weight +3): 1 per foot that is OFF the
    ground inside its swing window of the commanded gait clock.

    phase/freq [N], contact [N, 2] bool (left, right). Left window centred at
    phase 0.25, right at 0.75, half-width swing_period / 2 (Booster Gym 0.2).
    Zero while the clock is stopped. A REWARD, positive: it pays the foot for
    being in the air when the clock says swing, which is Booster Gym's only
    anti-drag mechanism -- it has no foot-height term.
    """
    half = 0.5 * swing_period
    running = freq > 0.0
    left = (torch.abs(phase - 0.25) < half) & running
    right = (torch.abs(phase - 0.75) < half) & running
    return ((left & ~contact[..., 0]).to(phase.dtype)
            + (right & ~contact[..., 1]).to(phase.dtype))


@torch.jit.script
def compute_toe_in(base_yaw, foot_yaw):
    # type: (Tensor, Tensor) -> Tensor
    """Signed toe-in of each foot relative to the base heading, rad, [N, 2].

    Positive = the toe points INWARD on either side (left foot yawed right,
    right foot yawed left), so the two columns are comparable and a mirror-
    symmetric gait gives equal values. A metric, not a reward.
    """
    rel = wrap_to_pi(foot_yaw - base_yaw.unsqueeze(-1))
    return torch.stack([-rel[..., 0], rel[..., 1]], dim=-1)


@torch.jit.script
def compute_location_reward(root_pos, prev_root_pos, tar_pos, tar_speed, dt,
                            pos_err_scale, vel_err_scale, pos_w, vel_w, stop_radius):
    # type: (Tensor, Tensor, Tensor, float, float, float, float, float, float, float) -> Tensor
    """Target-location reward of AMP (Peng et al. 2021, appendix A, eq. 12) with
    a stopping mask.

      r = pos_w * exp(-pos_err_scale * ||x* - x_root||^2)
        + vel_w * exp(-vel_err_scale * max(0, v* - d* . xdot_root)^2)

    planar (x, y). Paper values: pos_w 0.7, vel_w 0.3, pos_err_scale 0.5,
    vel_err_scale 1.0. The paper's xdot is the centre-of-mass velocity; the
    root's finite-difference velocity is used here (MimicKit's own location
    task does the same).

    THE MASK, a deliberate addition: eq. 12 read literally pays LESS for
    standing at the target than for walking past it -- standing still gives
    max(0, v* - 0) = v* and the velocity term drops to exp(-v*^2). Our task has
    to stop there (walk_to_stand), so inside stop_radius the velocity term is 1,
    as MimicKit's task_location_env does with its dist_threshold. Moving away
    from the target outside the radius gets velocity term 0.
    """
    diff = tar_pos[..., 0:2] - root_pos[..., 0:2]
    dist_sq = torch.sum(diff * diff, dim=-1)
    pos_r = torch.exp(-pos_err_scale * dist_sq)

    tar_dir = torch.nn.functional.normalize(diff, dim=-1)
    root_vel = (root_pos[..., 0:2] - prev_root_pos[..., 0:2]) / dt
    speed_to_tar = torch.sum(tar_dir * root_vel, dim=-1)
    vel_err = torch.clamp_min(tar_speed - speed_to_tar, 0.0)
    vel_r = torch.exp(-vel_err_scale * vel_err * vel_err)
    vel_r = torch.where(speed_to_tar <= 0.0, torch.zeros_like(vel_r), vel_r)

    inside = dist_sq < stop_radius * stop_radius
    vel_r = torch.where(inside, torch.ones_like(vel_r), vel_r)
    return pos_w * pos_r + vel_w * vel_r


def restore_still_tar_reward(reward, root_pos, prev_root_pos, tar_dir, tar_speed, dt,
                             vel_err_scale, tar_reward_w, still_eps=1e-6):
    """Undo compute_steering_reward's wrong-direction rule on STOP commands.

    task_steering_env.compute_steering_reward zeroes the velocity-tracking term
    whenever the base moves against tar_dir. With tar_speed > 0 that is a
    sensible "do not walk backwards"; with tar_speed == 0 it makes any backward
    drift cost the whole term while a forward drift only costs exp(-k v^2), a
    standing incentive to creep forward (measured: still-test drift is almost
    all forward, docs/t1/16 / 2026-10-15). Booster Gym has no such rule.

    Where tar_speed < still_eps and the rule fired, adds back
    tar_reward_w * exp(-vel_err_scale * |tar_speed * tar_dir - v_xy|^2), the
    exact term the rule had zeroed (for tar_speed == 0 it is exp(-k |v|^2)).
    still_eps 1e-6 = exact stops only; a larger value (e.g. 0.1 m/s) also
    covers the slow commands the uniform speed sampler draws. Everything else
    is returned unchanged.
    """
    v = (root_pos - prev_root_pos)[..., 0:2] / dt
    wrong = torch.sum(tar_dir * v, dim=-1) < 0
    still = tar_speed < still_eps
    err = tar_speed.unsqueeze(-1) * tar_dir - v
    term = tar_reward_w * torch.exp(-vel_err_scale * torch.sum(err * err, dim=-1))
    return reward + torch.where(wrong & still, term, torch.zeros_like(term))


# Hip roll sign, measured by FK on t1_firmware_derated.xml (2026-10-16): a
# POSITIVE hip roll moves the foot to +y on BOTH legs, i.e. abduction on the
# left and adduction on the right. Adduction = -q on the left, +q on the right.


@torch.jit.script
def compute_feet_clearance_penalty(foot_z, foot_vel_xy, contact, h):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Sum over the feet OFF the ground of max(0, h - dz) * |v_xy|: a swing foot that moves
    forward low (dragging) pays, a foot in contact or standing still does not.

    foot_z [N, F], foot_vel_xy [N, F, 2], contact [N, F] bool. dz = height above the LOWEST
    foot, the stance reference on uneven ground without a height lookup; the deficit is capped
    at h. No gait clock: the swing phase comes from contact, so the policy obs need not change.
    """
    dz = foot_z - torch.min(foot_z, dim=-1, keepdim=True)[0]
    deficit = torch.clamp(h - dz, 0.0, h)
    speed = torch.linalg.norm(foot_vel_xy, dim=-1)
    return torch.sum((~contact).to(foot_z.dtype) * deficit * speed, dim=-1)


@torch.jit.script
def compute_speed_gain(speed, lo, hi, k):
    # type: (Tensor, float, float, float) -> Tensor
    """Weight multiplier of the gait terms by commanded speed: k at lo, fading
    linearly to 1 at hi and staying 1 above; 1 below lo (stop commands keep
    their own terms). k = 1 is the identity (the term's original weight).

    m(v) = 1 + (k - 1) * clip((hi - v) / (hi - lo), 0, 1) for v >= lo, else 1.
    """
    ramp = torch.clamp((hi - speed) / (hi - lo), 0.0, 1.0)
    gain = 1.0 + (k - 1.0) * ramp
    return torch.where(speed < lo, torch.ones_like(gain), gain)


@torch.jit.script
def compute_still_penalty(root_vel_xy, feet_vel_xy, tar_speed, still_speed, foot_w):
    # type: (Tensor, Tensor, Tensor, float, float) -> Tensor
    """On stop commands only: ||v_root_xy|| + foot_w * mean over feet ||v_foot_xy||.

    root_vel_xy [N, 2], feet_vel_xy [N, F, 2], tar_speed [N] -> [N]; zero where
    tar_speed >= still_speed. The two ways of not standing still that the
    still test measures (2026-10-27): the base creeping (pdx +0.078 m/s) and
    the feet stepping in place (0.288 m/s) while the base barely moves.

    L1 norms on purpose. The velocity-tracking term that covers stop commands
    today, exp(-k |v|^2), is flat at zero: a 0.078 m/s creep costs 0.04 of the
    0.7 it weighs. A norm keeps a constant slope down to rest.
    """
    base = torch.sqrt(torch.sum(torch.square(root_vel_xy), dim=-1))
    feet = torch.mean(torch.sqrt(torch.sum(torch.square(feet_vel_xy), dim=-1)), dim=-1)
    pen = base + foot_w * feet
    return torch.where(tar_speed < still_speed, pen, torch.zeros_like(pen))


@torch.jit.script
def compute_hip_roll_adduction_penalty(hip_roll, thresh):
    # type: (Tensor, float) -> Tensor
    """sum over legs of max(0, adduction - thresh)^2, hip_roll [N, 2] (left,
    right) rad -> [N].

    One-sided: abduction (leg out) and any adduction up to thresh cost
    nothing. Meant for the COMMANDED hip roll (the action): in position control
    the realized angle is filtered by the actuator and barely reaches the tail
    the policy asks for (measured: target p05 -10..-13 deg vs realized -6..-9
    deg), which is the same reason joint_limit_on_action exists.
    """
    sign = torch.tensor([-1.0, 1.0], device=hip_roll.device, dtype=hip_roll.dtype)
    add = hip_roll * sign
    return torch.sum(torch.square(torch.clamp(add - thresh, min=0.0)), dim=-1)

