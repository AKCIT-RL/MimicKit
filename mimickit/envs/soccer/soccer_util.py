"""Soccer task building blocks (arXiv:2511.03996, Table 3).

Pure-torch, batch-first functions shared by the soccer envs. All positions are
world-frame unless noted; planar quantities use (x, y). The task rewards follow
the paper: potential-based shaping terms (potential = Euclidean planar
distance) for robot->ball and ball->goal, a terminal goal reward, and shaping
components for the arch/inside-foot kick. No simulator dependencies.
"""

import math

import numpy as np
import torch
from typing import Tuple

import util.torch_util as torch_util


@torch.jit.script
def compute_soccer_observations(root_pos, root_rot, ball_pos, goal_pos, goal_dir):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor) -> Tensor
    """Task observation: ball/goal in the robot's heading frame.

    ball_pos: [N, 3] world; goal_pos: [N, 2] goal-line center (x, y);
    goal_dir: [N, 2] unit normal of the goal pointing into the field.
    Returns [N, 6]: local ball (x, y), local goal center (x, y),
    local goal dir (cos, sin).
    """
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)

    ball_rel = ball_pos - root_pos
    local_ball = torch_util.quat_rotate(heading_inv_rot, ball_rel)

    goal_rel3d = torch.cat([goal_pos - root_pos[..., 0:2],
                            torch.zeros_like(goal_pos[..., 0:1])], dim=-1)
    local_goal = torch_util.quat_rotate(heading_inv_rot, goal_rel3d)

    goal_dir3d = torch.cat([goal_dir, torch.zeros_like(goal_dir[..., 0:1])], dim=-1)
    local_goal_dir = torch_util.quat_rotate(heading_inv_rot, goal_dir3d)

    obs = torch.cat([local_ball[..., 0:2], local_goal[..., 0:2],
                     local_goal_dir[..., 0:2]], dim=-1)
    return obs


@torch.jit.script
def compute_proprio_frame(root_rot, root_ang_vel, dof_pos, dof_vel, prev_action, init_dof_pos):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) -> Tensor
    """Measurable proprioceptive frame (paper Table 2 actor obs).

    Only quantities readable from the onboard IMU + joint encoders + the
    policy's own output: projected gravity (base frame), base angular
    velocity (base frame), joint position offsets from the default pose,
    joint velocities and the previous action. No linear velocity, no base
    height, no key-body positions (those stay critic-only).
    Returns [N, 6 + 3 * D].
    """
    inv_rot = torch_util.quat_conjugate(root_rot)
    gravity = torch.zeros_like(root_ang_vel)
    gravity[..., 2] = -1.0
    proj_gravity = torch_util.quat_rotate(inv_rot, gravity)
    local_ang_vel = torch_util.quat_rotate(inv_rot, root_ang_vel)
    dof_offset = dof_pos - init_dof_pos
    return torch.cat([proj_gravity, local_ang_vel, dof_offset, dof_vel, prev_action], dim=-1)


@torch.jit.script
def compute_ball_state_local(root_pos, root_rot, ball_pos, ball_vel):
    # type: (Tensor, Tensor, Tensor, Tensor) -> Tensor
    """True planar ball position and velocity in the robot's heading frame.

    Decoder reconstruction target (paper Fig. 4B) and the extra dynamics the
    privileged critic sees. Returns [N, 4]: local ball (x, y), local ball
    velocity (x, y).
    """
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)
    local_ball = torch_util.quat_rotate(heading_inv_rot, ball_pos - root_pos)
    local_ball_vel = torch_util.quat_rotate(heading_inv_rot, ball_vel)
    return torch.cat([local_ball[..., 0:2], local_ball_vel[..., 0:2]], dim=-1)


@torch.jit.script
def compute_ball_steer_command(root_pos, ball_pos, stop_dist, speed_max):
    # type: (Tensor, Tensor, float, float) -> Tensor
    """Auto steering command toward the ball (T1 kicking-env style).

    The command fills the steering-task obs slots of a policy warm-started
    from a steering checkpoint, so the pretrained velocity tracking drags the
    robot to the ball without relying on exploration. Speed ramps linearly
    with distance beyond ``stop_dist`` (command is zeroed near the ball so
    the kick rewards take over) and saturates at ``speed_max``.

    Returns [N, 3]: world-frame unit target dir (x, y) and target speed.
    """
    delta = ball_pos[..., 0:2] - root_pos[..., 0:2]
    dist = torch.norm(delta, dim=-1)
    tar_dir = delta / torch.clamp_min(dist, 1e-6).unsqueeze(-1)
    tar_speed = torch.clamp(dist - stop_dist, min=0.0, max=speed_max)
    return torch.cat([tar_dir, tar_speed.unsqueeze(-1)], dim=-1)


@torch.jit.script
def compute_ball_chase_reward(root_pos, prev_root_pos, ball_pos, stop_dist, speed_max, dt, vel_err_scale):
    # type: (Tensor, Tensor, Tensor, float, float, float, float) -> Tensor
    """Dense chase reward: the steering task's velocity-tracking reward
    (``task_steering_env.compute_steering_reward``, without the facing term)
    against the auto ball command of ``compute_ball_steer_command``.

    r = exp(-vel_err_scale * |v_cmd - v_root|^2) in [0, 1], zeroed when the root
    moves away from the ball. State-based, so unlike the approach potential it
    pays a steady, graded reward for walking toward the ball at the commanded
    speed and cannot be farmed by teleporting the ball. Returns [N].
    """
    cmd = compute_ball_steer_command(root_pos, ball_pos, stop_dist, speed_max)
    tar_dir = cmd[..., 0:2]
    tar_vel = cmd[..., 2].unsqueeze(-1) * tar_dir
    root_vel = (root_pos[..., 0:2] - prev_root_pos[..., 0:2]) / dt
    err = torch.sum(torch.square(tar_vel - root_vel), dim=-1)
    reward = torch.exp(-vel_err_scale * err)
    proj_speed = torch.sum(tar_dir * root_vel, dim=-1)
    return torch.where(proj_speed < 0.0, torch.zeros_like(reward), reward)


@torch.jit.script
def compute_ball_align_reward(root_pos, root_rot, ball_pos, stop_dist, angle_scale):
    # type: (Tensor, Tensor, Tensor, float, float) -> Tensor
    """Facing-the-ball reward: exp(-angle_scale * err^2), err = signed heading
    error (rad, wrapped) between the root heading and the root->ball bearing.
    Zero within ``stop_dist`` of the ball (the kick pose owns that range).
    A pure function of the state: a robot with the ball behind it only gets
    paid by turning. Returns [N]."""
    to_ball = ball_pos[..., 0:2] - root_pos[..., 0:2]
    bearing = torch.atan2(to_ball[..., 1], to_ball[..., 0])
    ref = torch.zeros_like(root_rot[..., 0:3])
    ref[..., 0] = 1.0
    fwd = torch_util.quat_rotate(root_rot, ref)
    heading = torch.atan2(fwd[..., 1], fwd[..., 0])
    err = bearing - heading
    err = torch.atan2(torch.sin(err), torch.cos(err))
    reward = torch.exp(-angle_scale * err * err)
    far = torch.norm(to_ball, dim=-1) > stop_dist
    return torch.where(far, reward, torch.zeros_like(reward))


@torch.jit.script
def compute_kick_direction_reward(ball_pos, ball_vel, goal_pos, min_vel, decay_tau,
                                  ball_moving_time, max_reward):
    # type: (Tensor, Tensor, Tensor, float, float, Tensor, float) -> Tensor
    """Ball velocity toward the goal, above a minimum speed (T1 kicking env).

    Only the planar velocity component projected on the ball->goal direction
    counts, minus ``min_vel`` (accidental touches and slow dribbles pay
    nothing). The exponential decay over ``ball_moving_time`` concentrates
    the credit at the impact instead of paying while the ball coasts.
    """
    to_goal = goal_pos - ball_pos[..., 0:2]
    to_goal = to_goal / torch.clamp_min(torch.norm(to_goal, dim=-1, keepdim=True), 1e-6)
    v_dir = torch.sum(ball_vel[..., 0:2] * to_goal, dim=-1)
    above = torch.clamp_min(v_dir - min_vel, 0.0)
    decay = torch.exp(-ball_moving_time / decay_tau)
    return torch.clamp(above * decay, min=0.0, max=max_reward)


@torch.jit.script
def compute_ball_approach_reward(root_pos, prev_root_pos, ball_pos, prev_ball_pos):
    # type: (Tensor, Tensor, Tensor, Tensor) -> Tensor
    """Potential-based robot->ball shaping: r = d_prev - d_curr (planar)."""
    curr_d = torch.linalg.norm(ball_pos[..., 0:2] - root_pos[..., 0:2], dim=-1)
    prev_d = torch.linalg.norm(prev_ball_pos[..., 0:2] - prev_root_pos[..., 0:2], dim=-1)
    return prev_d - curr_d


@torch.jit.script
def compute_kick_position_reward(root_pos, ball_pos, goal_pos, near_dist: float):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Robot behind the ball (ball->goal side) while close to it (c9 aim).

    alignment = cos(robot->ball, ball->goal) in the plane: 1 when the robot
    sits between the ball and its own goal side, facing the goal through the
    ball. Paid only within ``near_dist`` of the ball so it is a setup term,
    not a chase term. Returns [N] in [0, 1].
    """
    rb = ball_pos[..., 0:2] - root_pos[..., 0:2]
    bg = goal_pos - ball_pos[..., 0:2]
    dist = torch.linalg.norm(rb, dim=-1)
    cos_ang = torch.sum(rb * bg, dim=-1) / torch.clamp_min(
        torch.linalg.norm(rb, dim=-1) * torch.linalg.norm(bg, dim=-1), 1e-6)
    align = torch.clamp(cos_ang, min=0.0)
    near = torch.clamp(1.0 - dist / near_dist, min=0.0)
    return align * align * near


@torch.jit.script
def compute_goal_progress_reward(ball_pos, prev_ball_pos, goal_pos):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """Potential-based ball->goal shaping: r = d_prev - d_curr (planar)."""
    curr_d = torch.linalg.norm(goal_pos - ball_pos[..., 0:2], dim=-1)
    prev_d = torch.linalg.norm(goal_pos - prev_ball_pos[..., 0:2], dim=-1)
    return prev_d - curr_d


@torch.jit.script
def compute_goal_scored_flags(ball_pos, goal_pos, goal_dir, goal_width, ball_radius):
    # type: (Tensor, Tensor, Tensor, float, float) -> Tensor
    """Ball fully crossed the goal line within the goal mouth.

    goal_dir points into the field, so "behind the line" is a negative
    projection onto goal_dir beyond the ball radius.
    """
    rel = ball_pos[..., 0:2] - goal_pos
    depth = torch.sum(rel * goal_dir, dim=-1)
    lateral = rel[..., 0] * (-goal_dir[..., 1]) + rel[..., 1] * goal_dir[..., 0]

    crossed = depth < -ball_radius
    in_mouth = torch.abs(lateral) < 0.5 * goal_width
    return torch.logical_and(crossed, in_mouth)


@torch.jit.script
def compute_out_of_bounds_flags(ball_pos, field_length, field_width):
    # type: (Tensor, float, float) -> Tensor
    """Ball center left the field centered at the origin (length: x, width: y)."""
    out_x = torch.abs(ball_pos[..., 0]) > 0.5 * field_length
    out_y = torch.abs(ball_pos[..., 1]) > 0.5 * field_width
    return torch.logical_or(out_x, out_y)


@torch.jit.script
def compute_ball_out_flags(ball_pos, field_length, field_width, goal_pos, goal_dir,
                           goal_width, ball_radius):
    # type: (Tensor, float, float, Tensor, Tensor, float, float) -> Tensor
    """Out-of-bounds that does not fire inside the goal mouth corridor.

    The center-based OOB test trips on the goal line before the
    fully-across goal test (depth < -ball_radius) can fire. Exempt the thin
    corridor behind the goal mouth so a scoring ball is flagged as a goal,
    never as out.
    """
    oob = compute_out_of_bounds_flags(ball_pos, field_length, field_width)

    rel = ball_pos[..., 0:2] - goal_pos
    depth = torch.sum(rel * goal_dir, dim=-1)
    lateral = rel[..., 0] * (-goal_dir[..., 1]) + rel[..., 1] * goal_dir[..., 0]

    slack = 0.05
    in_corridor = torch.abs(lateral) < 0.5 * goal_width + ball_radius
    crossing_band = depth >= -(ball_radius + slack)
    exempt = torch.logical_and(in_corridor, crossing_band)

    return torch.logical_and(oob, torch.logical_not(exempt))


@torch.jit.script
def apply_ball_event_dones(done, goal_scored, ball_oob, null_val, succ_val, fail_val):
    # type: (Tensor, Tensor, Tensor, int, int, int) -> Tuple[Tensor, Tensor]
    """Paper 4.1: goal and ball-out terminate the episode (bootstrap cut).

    Dones already decided by the caller (fall, timeout) take precedence;
    only NULL envs are updated. Returns (done, soft_mask); soft envs keep
    the robot state on reset and only the ball is repositioned.
    """
    undecided = done == null_val
    goal_done = torch.logical_and(goal_scored, undecided)
    oob_done = torch.logical_and(ball_oob, undecided)
    done = done.clone()
    done[goal_done] = succ_val
    done[oob_done] = fail_val
    soft = torch.logical_or(goal_done, oob_done)
    return done, soft


@torch.jit.script
def compute_stagnation_flags(root_pos, window_root_pos, move_threshold):
    # type: (Tensor, Tensor, float) -> Tensor
    """Robot displaced less than move_threshold (planar) since window_root_pos
    (the root position recorded ~1 s ago)."""
    disp = torch.linalg.norm(root_pos[..., 0:2] - window_root_pos[..., 0:2], dim=-1)
    return disp < move_threshold


@torch.jit.script
def compute_kick_components(root_rot, foot_vel, ball_contact):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """Sideways/forward foot-velocity magnitudes while touching the ball.

    foot_vel: [N, 3] world velocity of the kicking foot; ball_contact: [N]
    bool/float mask. Returns [N, 2]: (sideways speed |v_y|, forward speed
    max(v_x, 0)) in the heading frame, zeroed without contact. The env weighs
    these (+w sideways, -w forward) to shape the arch/inside-foot kick.
    """
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)
    local_vel = torch_util.quat_rotate(heading_inv_rot, foot_vel)

    sideways = torch.abs(local_vel[..., 1])
    forward = torch.clamp_min(local_vel[..., 0], 0.0)

    contact = ball_contact.type_as(sideways)
    components = torch.stack([sideways * contact, forward * contact], dim=-1)
    return components


@torch.jit.script
def compute_behind_spawn_offsets(n: int, dist_min: float, dist_max: float,
                                 half_cone_rad: float, device: torch.device):
    """Planar offsets in the robot heading frame, sampled in the REAR cone
    (c10 search curriculum): distance U(dist_min, dist_max), angle U(pi -
    half_cone, pi + half_cone) measured from the +x (forward) axis. A spawn
    behind the robot starts outside the camera FOV, forcing a body-turn
    search instead of a head-only sweep. Returns [n, 2]."""
    d = dist_min + (dist_max - dist_min) * torch.rand(n, device=device)
    theta = np.pi + (2.0 * torch.rand(n, device=device) - 1.0) * half_cone_rad
    return torch.stack([d * torch.cos(theta), d * torch.sin(theta)], dim=-1)


@torch.jit.script
def compute_kick_alignment_reward(foot_vel, ball_pos, goal_pos, ball_contact,
                                  power: float = 4.0):
    # type: (Tensor, Tensor, Tensor, Tensor, float) -> Tensor
    """Alignment of the foot's planar velocity with the ball->goal direction
    at ball contact (c8 aiming). cos^power concentrates the credit on tight
    alignment: power 4 pays 0.56 at 30 deg, power 8 pays 0.31 (c11 sharper).
    Returns [N], zeroed without contact. Unlike kick_direction (speed toward
    goal), this only scores the IMPACT GEOMETRY: the foot must move where
    the goal is.
    """
    to_goal = goal_pos - ball_pos[..., 0:2]
    to_goal = to_goal / torch.clamp_min(torch.norm(to_goal, dim=-1, keepdim=True), 1e-6)
    fv = foot_vel[..., 0:2]
    speed = torch.norm(fv, dim=-1)
    cos_ang = torch.sum(fv * to_goal, dim=-1) / torch.clamp_min(speed, 1e-6)
    cos_ang = torch.clamp(cos_ang, min=0.0)
    align = torch.pow(cos_ang, power)
    return align * ball_contact.type_as(align) * (speed > 0.5).type_as(align)


@torch.jit.script
def compute_foot_proximity_penalty(left_foot_pos, right_foot_pos, min_dist):
    # type: (Tensor, Tensor, float) -> Tensor
    """Positive magnitude when the feet are closer than min_dist (planar)."""
    d = torch.linalg.norm(left_foot_pos[..., 0:2] - right_foot_pos[..., 0:2], dim=-1)
    return torch.clamp_min(min_dist - d, 0.0)


@torch.jit.script
def compute_action_rate_penalty(action, prev_action):
    # type: (Tensor, Tensor) -> Tensor
    """Squared action change per step: ||a_t - a_{t-1}||^2."""
    diff = action - prev_action
    return torch.sum(torch.square(diff), dim=-1)


@torch.jit.script
def compute_joint_limit_penalty(dof_pos, dof_low, dof_high):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """Total excursion beyond the joint limits (0 when inside)."""
    below = torch.clamp_min(dof_low - dof_pos, 0.0)
    above = torch.clamp_min(dof_pos - dof_high, 0.0)
    return torch.sum(below + above, dim=-1)


@torch.jit.script
def compute_knee_bend_penalty(dof_pos, knee_ids, min_angle: float):
    # type: (Tensor, Tensor, float) -> Tensor
    """Total shortfall of the knee flexion below ``min_angle`` (rad), summed over
    the knees (0 when every knee is bent at least that much). The T1 knee range is
    [0, 2.145] rad, so a straight leg sits on the lower limit."""
    knee = dof_pos.index_select(-1, knee_ids)
    return torch.sum(torch.clamp_min(min_angle - knee, 0.0), dim=-1)


@torch.jit.script
def compute_kick_leg_knee_penalty(dof_pos, knee_ids, foot, k, steps: int, min_angle: float):
    # type: (Tensor, Tensor, Tensor, Tensor, int, float) -> Tensor
    """Locked knee of the kicking leg after a power kick (kps1l, docs/t1/44): normalised shortfall
    clamp(min_angle - q_knee, 0) / min_angle of the knee of ``foot`` (index into knee_ids, -1 = none),
    while 0 <= k < steps (k = steps since the first kick contact). 0 elsewhere; 1 = leg fully straight."""
    on = (foot >= 0) & (k >= 0) & (k < steps)
    knee = dof_pos.index_select(-1, knee_ids)
    q = torch.gather(knee, 1, foot.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    pen = torch.clamp_min(min_angle - q, 0.0) / max(min_angle, 1.0e-6)
    return on.float() * pen


@torch.jit.script
def compute_gait_air_slide(contact, foot_vel_xy, air_t, on, dt: float, air_min: float, air_max: float):
    # type: (Tensor, Tensor, Tensor, Tensor, float, float, float) -> Tuple[Tensor, Tensor, Tensor]
    # contact [n, f] bool, foot_vel_xy [n, f, 2], air_t [n, f] seconds the foot has been off the ground, on [n] bool.
    # air: on each touchdown pay min(air_t, air_max) - air_min (a short shuffle step is negative); slide: xy speed of
    # the feet that are on the ground (a dragged foot). Both are zero where on is False. Returns (air_r, slide_pen, air_t).
    touchdown = contact & (air_t > 0.0)
    air_r = torch.sum(touchdown.float() * (torch.clamp_max(air_t, air_max) - air_min), dim=-1)
    slide = torch.sum(contact.float() * torch.linalg.norm(foot_vel_xy, dim=-1), dim=-1)
    new_air = torch.where(contact, torch.zeros_like(air_t), air_t + dt)
    onf = on.float()
    return air_r * onf, slide * onf, new_air


@torch.jit.script
def compute_gait_apex(contact, sole_z, lift_z, apex, air_t, on, h_min: float, h_max: float):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, float) -> Tuple[Tensor, Tensor, Tensor]
    # contact [n, f] bool, sole_z [n, f] lowest foot-box corner height (world), lift_z [n, f] sole_z at the last
    # grounded step, apex [n, f] highest sole_z - lift_z since lift-off, air_t [n, f] air time BEFORE this step's update.
    # On each touchdown pay min(apex, h_max) - h_min (a low shuffle step is negative). Relative to the lift-off height,
    # so the uneven ground does not need a height lookup. Zero where on is False. Returns (apex_r, lift_z, apex).
    touchdown = contact & (air_t > 0.0)
    apex_r = torch.sum(touchdown.float() * (torch.clamp_max(apex, h_max) - h_min), dim=-1)
    new_lift = torch.where(contact, sole_z, lift_z)
    new_apex = torch.where(contact, torch.zeros_like(apex), torch.maximum(apex, sole_z - lift_z))
    return apex_r * on.float(), new_lift, new_apex


@torch.jit.script
def compute_torso_lean_penalty(root_rot, max_lean: float):
    # type: (Tensor, float) -> Tensor
    """Forward lean of the torso beyond ``max_lean`` (unit-vector component, about
    sin(angle)). The lean is the x component of the world vertical in the root frame
    (xyzw quaternion), the same quantity as utils/imitation_metrics; negative = forward."""
    lean_x = 2.0 * (root_rot[..., 0] * root_rot[..., 2] - root_rot[..., 3] * root_rot[..., 1])
    return torch.clamp_min(-lean_x - max_lean, 0.0)


@torch.jit.script
def compute_torso_side_penalty(root_rot, max_side: float):
    # type: (Tensor, float) -> Tensor
    """Sideways lean of the torso beyond ``max_side``, to either side: the y component of
    the world vertical in the root frame (xyzw quaternion), about sin(angle)."""
    side = 2.0 * (root_rot[..., 1] * root_rot[..., 2] + root_rot[..., 3] * root_rot[..., 0])
    return torch.clamp_min(torch.abs(side) - max_side, 0.0)


@torch.jit.script
def compute_near_ball_scale(root_pos, ball_pos, radius: float, extra: float):
    # type: (Tensor, Tensor, float, float) -> Tensor
    """Penalty multiplier 1 + extra * clamp(1 - d/radius, 0, 1), d = planar distance
    to the ball. extra = 0 gives exactly 1 (no change)."""
    d = torch.linalg.norm(root_pos[..., 0:2] - ball_pos[..., 0:2], dim=-1)
    return 1.0 + extra * torch.clamp(1.0 - d / radius, 0.0, 1.0)


@torch.jit.script
def compute_arm_pose_penalty(dof_pos, arm_ids, arm_target, tol: float):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Total deviation of the chosen arm joints from a target pose beyond ``tol`` rad
    (0 inside the band). Targets are in the order of ``arm_ids``."""
    q = dof_pos.index_select(-1, arm_ids)
    return torch.sum(torch.clamp_min(torch.abs(q - arm_target) - tol, 0.0), dim=-1)


@torch.jit.script
def compute_ball_contact_flags(foot_pos, ball_pos, contact_dist):
    # type: (Tensor, Tensor, float) -> Tensor
    """Foot within contact_dist of the ball center (3D)."""
    d = torch.linalg.norm(foot_pos - ball_pos, dim=-1)
    return d < contact_dist


@torch.jit.script
def compute_base_accel_penalty(root_vel, prev_root_vel, dt):
    # type: (Tensor, Tensor, float) -> Tensor
    """Squared base acceleration: ||(v_t - v_{t-1}) / dt||^2."""
    accel = (root_vel - prev_root_vel) / dt
    return torch.sum(torch.square(accel), dim=-1)


def build_field_line_segments(field_length, field_width, goal_width,
                              goal_area_length=1.0, goal_area_width=4.0,
                              penalty_area_length=3.0, penalty_area_width=6.0,
                              penalty_mark_dist=2.1, center_circle_radius=1.5,
                              line_z=0.02, goal_post_height=1.25,
                              circle_segments=24):
    """Viewer-only field markings (RoboCup AdultSize layout by default).

    Numpy, field-local frame (field center at the origin, active goal on the
    +x edge). Returns (starts [S, 3], ends [S, 3], colors [S, 4]) float32 for
    ``engine.draw_lines``. Purely cosmetic: no physics, obs or reward use.
    """
    import numpy as np

    hl = 0.5 * field_length
    hw = 0.5 * field_width
    z = line_z
    white = (1.0, 1.0, 1.0, 1.0)
    green = (0.1, 0.9, 0.2, 1.0)

    segs = []  # (x0, y0, z0, x1, y1, z1, color)

    def add(p0, p1, col=white):
        segs.append((p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], col))

    # touch lines + goal lines (perimeter)
    add((-hl, -hw, z), (hl, -hw, z))
    add((-hl, hw, z), (hl, hw, z))
    add((-hl, -hw, z), (-hl, hw, z))
    add((hl, -hw, z), (hl, hw, z))

    # halfway line + center circle
    add((0.0, -hw, z), (0.0, hw, z))
    ang = np.linspace(0.0, 2.0 * np.pi, circle_segments + 1)
    cx = center_circle_radius * np.cos(ang)
    cy = center_circle_radius * np.sin(ang)
    for i in range(circle_segments):
        add((cx[i], cy[i], z), (cx[i + 1], cy[i + 1], z))

    # goal/penalty areas + penalty mark, both ends (sign = goal-line side)
    for sign in (1.0, -1.0):
        for depth, width in ((goal_area_length, goal_area_width),
                             (penalty_area_length, penalty_area_width)):
            xg = sign * hl                # goal line
            xf = sign * (hl - depth)      # front edge of the area
            hw_a = 0.5 * width
            add((xg, -hw_a, z), (xf, -hw_a, z))
            add((xg, hw_a, z), (xf, hw_a, z))
            add((xf, -hw_a, z), (xf, hw_a, z))
        xm = sign * (hl - penalty_mark_dist)
        add((xm - 0.1, 0.0, z), (xm + 0.1, 0.0, z))
        add((xm, -0.1, z), (xm, 0.1, z))

    # active goal mouth on +x: highlighted line + two vertical posts
    hg = 0.5 * goal_width
    add((hl, -hg, z), (hl, hg, z), green)
    add((hl, -hg, z), (hl, -hg, goal_post_height), green)
    add((hl, hg, z), (hl, hg, goal_post_height), green)
    add((hl, -hg, goal_post_height), (hl, hg, goal_post_height), green)

    arr = np.array([s[:6] for s in segs], dtype=np.float32)
    cols = np.array([s[6] for s in segs], dtype=np.float32)
    return arr[:, 0:3].copy(), arr[:, 3:6].copy(), cols


def compute_field_offsets(num_envs, field_length, field_width, field_sep):
    """Per-env field centers on a centered grid (world frame).

    Single source of truth for the field layout: the env places fields with
    these offsets and the engine sizes the uneven-ground mesh from the same
    grid (see ``compute_field_grid_extent``). Returns float32 [N, 2].
    """
    n_cols = int(np.ceil(np.sqrt(num_envs)))
    n_rows = int(np.ceil(num_envs / n_cols))
    pitch_x = field_length + 2.0 * field_sep
    pitch_y = field_width + 2.0 * field_sep
    idx = np.arange(num_envs)
    col = (idx % n_cols).astype(np.float32)
    row = (idx // n_cols).astype(np.float32)
    offsets = np.zeros([num_envs, 2], dtype=np.float32)
    offsets[:, 0] = (col - 0.5 * (n_cols - 1)) * pitch_x
    offsets[:, 1] = (row - 0.5 * (n_rows - 1)) * pitch_y
    return offsets


def compute_field_grid_extent(num_envs, field_length, field_width, field_sep):
    """Total (size_x, size_y) in meters of the field grid, centered at the
    origin. Covers every field of ``compute_field_offsets`` including the
    separation strip around each one."""
    n_cols = int(np.ceil(np.sqrt(num_envs)))
    n_rows = int(np.ceil(num_envs / n_cols))
    size_x = n_cols * (field_length + 2.0 * field_sep)
    size_y = n_rows * (field_width + 2.0 * field_sep)
    return size_x, size_y


def compute_anneal_scale(samples, start_samples, end_samples):
    """Linear 1 -> 0 anneal factor over a sample budget.

    start_samples < 0 disables the anneal (always 1). end_samples <=
    start_samples makes the schedule a step: 1 before start, 0 at/after it
    (used by eval configs to zero the steering crutch outright).
    """
    if (start_samples < 0):
        return 1.0
    if (samples < start_samples):
        return 1.0
    if (end_samples <= start_samples):
        return 0.0
    frac = (samples - start_samples) / float(end_samples - start_samples)
    return float(np.clip(1.0 - frac, 0.0, 1.0))


def compute_curriculum_progress(samples, start_samples, end_samples):
    """Linear 0 -> 1 difficulty ramp over a sample budget.

    start_samples < 0 disables the curriculum (always 1: full difficulty,
    baseline behavior). Before start: 0 (easy). end_samples <= start_samples
    makes it a step at start.
    """
    if (start_samples < 0):
        return 1.0
    if (samples < start_samples):
        return 0.0
    if (end_samples <= start_samples):
        return 1.0
    frac = (samples - start_samples) / float(end_samples - start_samples)
    return float(np.clip(frac, 0.0, 1.0))


@torch.jit.script
def compute_perception_noise_std(dist, dist_coef: float, base_std: float):
    # type: (Tensor, float, float) -> Tensor
    """Ball-position noise std as a function of distance (paper section 9):
    sigma = dist_coef * d + base_std (paper: 0.124 * d + 0.149)."""
    return dist_coef * dist + base_std


@torch.jit.script
def compute_ball_detection_prob(dist, in_fov, base_prob: float,
                                full_range: float, decay_range: float):
    # type: (Tensor, Tensor, float, float, float) -> Tensor
    """Detection probability of the ball (paper section 9).

    base_prob inside the FOV up to full_range meters, decaying linearly to 0
    over the next decay_range meters; 0 outside the FOV.
    dist: [N] planar robot->ball distance; in_fov: [N] bool.
    """
    decay = 1.0 - (dist - full_range) / decay_range
    prob = base_prob * torch.clamp(decay, min=0.0, max=1.0)
    prob = torch.where(dist <= full_range,
                       torch.full_like(prob, base_prob), prob)
    prob = prob * in_fov.float()
    return prob


@torch.jit.script
def compute_ball_in_fov(root_pos, root_rot, ball_pos, fov_half_rad: float):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Whether the ball bearing is within +-fov_half_rad of the robot heading.

    fov_half_rad <= 0 disables the check (always True). Uses the heading
    (yaw-only) frame; returns [N] bool.
    """
    if (fov_half_rad <= 0.0):
        return torch.ones_like(root_pos[..., 0], dtype=torch.bool)
    heading_inv_rot = torch_util.calc_heading_quat_inv(root_rot)
    ball_rel = ball_pos - root_pos
    local_ball = torch_util.quat_rotate(heading_inv_rot, ball_rel)
    bearing = torch.atan2(local_ball[..., 1], local_ball[..., 0])
    return torch.abs(bearing) <= fov_half_rad


@torch.jit.script
def compute_ball_in_fov_body(body_pos, body_rot, ball_pos, fov_half_rad: float):
    # type: (Tensor, Tensor, Tensor, float) -> Tensor
    """Whether the ball lies inside the cone of half-angle fov_half_rad about
    the +x (boresight) axis of a camera body (Frente G: actuated head).

    Full 3D check, unlike the planar heading-frame compute_ball_in_fov.
    fov_half_rad <= 0 disables the check (always True). Returns [N] bool.
    """
    if (fov_half_rad <= 0.0):
        return torch.ones_like(body_pos[..., 0], dtype=torch.bool)
    ball_rel = ball_pos - body_pos
    local_ball = torch_util.quat_rotate(torch_util.quat_conjugate(body_rot), ball_rel)
    dist = torch.clamp(torch.linalg.norm(local_ball, dim=-1), min=1e-6)
    cos_ang = local_ball[..., 0] / dist
    return cos_ang >= math.cos(fov_half_rad)


@torch.jit.script
def compute_head_gaze_reward(head_pos, head_rot, ball_pos):
    # type: (Tensor, Tensor, Tensor) -> Tensor
    """Cosine of the angle between the head boresight (+x) and the ball
    direction, clamped to [0, 1]: 1 looking straight at the ball, 0 from
    90 deg off-axis (paper Table 3: keep the ball centered in the FOV).
    """
    ball_rel = ball_pos - head_pos
    local_ball = torch_util.quat_rotate(torch_util.quat_conjugate(head_rot), ball_rel)
    dist = torch.clamp(torch.linalg.norm(local_ball, dim=-1), min=1e-6)
    return torch.clamp(local_ball[..., 0] / dist, min=0.0, max=1.0)


@torch.jit.script
def compute_head_gaze_angles(head_pos, head_rot, ball_pos):
    # type: (Tensor, Tensor, Tensor) -> Tuple[Tensor, Tensor]
    """|yaw| and |pitch| of the ball in the head frame, radians, each capped at
    pi/2 (paper Table 4 penalizes head pitch and yaw separately, -0.5 each).

    yaw is the bearing in the head's horizontal plane, pitch the elevation off
    that plane. Capped so a ball behind the robot costs a bounded amount
    instead of pushing the head against its joint limit.
    """
    ball_rel = ball_pos - head_pos
    local = torch_util.quat_rotate(torch_util.quat_conjugate(head_rot), ball_rel)
    yaw = torch.abs(torch.atan2(local[..., 1], local[..., 0]))
    horiz = torch.sqrt(local[..., 0] * local[..., 0] + local[..., 1] * local[..., 1])
    pitch = torch.abs(torch.atan2(local[..., 2], horiz))
    half_pi = 1.5707963267948966
    return torch.clamp(yaw, max=half_pi), torch.clamp(pitch, max=half_pi)


_GATE_OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}


def parse_curriculum_gates(raw):
    """Validate the `curriculum_gates` config. Each gate stops the schedule clock at
    `at` samples until every condition ({metric: [op, value]}) holds for `hold_iters`
    consecutive diagnostic windows with at least `min_episodes` finished episodes."""
    gates = []
    last_at = -1.0
    for g in (raw or []):
        g = dict(g)
        at = float(g.pop("at"))
        hold = int(g.pop("hold_iters", 5))
        min_eps = int(g.pop("min_episodes", 64))
        assert at > last_at, "curriculum_gates 'at' must be strictly increasing"
        assert hold >= 1 and min_eps >= 1
        conds = []
        for metric, cond in g.items():
            op, val = cond
            assert op in _GATE_OPS, "gate op must be one of {}".format(list(_GATE_OPS))
            conds.append((metric, op, float(val)))
        assert len(conds) > 0, "a gate needs at least one condition"
        gates.append({"at": at, "hold": hold, "min_eps": min_eps, "conds": conds})
        last_at = at
    return gates


class GateClock:
    """Schedule clock that waits at performance gates. Without gates it is the plain
    sample count (start + steps * envs)."""

    def __init__(self, gates, start=0.0):
        self.gates = gates
        self.clock = float(start)
        # a resumed clock already passed the gates behind it (else advance() would pull it back)
        self.idx = sum(1 for g in gates if g["at"] < self.clock)
        self.hold = 0
        self.stalled_iters = 0

    def advance(self, n):
        cap = self.gates[self.idx]["at"] if self.idx < len(self.gates) else float("inf")
        self.clock = min(self.clock + n, cap)

    def update(self, metrics, episodes):
        """Feed one diagnostics window. Returns True when a gate opened. Only the gate
        the clock is parked at is evaluated; windows with too few episodes are ignored."""
        if (self.idx >= len(self.gates)):
            return False
        gate = self.gates[self.idx]
        if (self.clock < gate["at"]):
            return False
        self.stalled_iters += 1
        if (episodes < gate["min_eps"]):
            return False
        ok = all(_GATE_OPS[op](metrics.get(m, 0.0), v) for m, op, v in gate["conds"])
        self.hold = self.hold + 1 if ok else 0
        if (self.hold >= gate["hold"]):
            self.idx += 1
            self.hold = 0
            self.stalled_iters = 0
            return True
        return False

    def info(self):
        return {"gate_clock": self.clock, "gate_idx": float(self.idx),
                "gate_hold": float(self.hold), "gate_stalled_iters": float(self.stalled_iters)}


def sample_kick_target(ball_xy, goal_xy, d_lo, d_hi, ang_max, field_length, field_width, field_offset, margin):
    # type: (Tensor, Tensor, float, float, float, float, float, Tensor, float) -> Tensor
    """Kick target T [N, 2] (world): d ~ U(d_lo, d_hi) from the ball, at an angle U(-ang_max, ang_max)
    (rad) around the ball->goal direction, clamped into the field (margin from the lines)."""
    n = ball_xy.shape[0]
    to_goal = goal_xy - ball_xy
    base = torch.atan2(to_goal[:, 1], to_goal[:, 0])
    ang = base + (2.0 * torch.rand([n], device=ball_xy.device) - 1.0) * ang_max
    d = d_lo + (d_hi - d_lo) * torch.rand([n], device=ball_xy.device)
    tgt = ball_xy + d.unsqueeze(-1) * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    lo = field_offset + torch.tensor([-0.5 * field_length + margin, -0.5 * field_width + margin], device=ball_xy.device)
    hi = field_offset + torch.tensor([0.5 * field_length - margin, 0.5 * field_width - margin], device=ball_xy.device)
    return torch.max(torch.min(tgt, hi), lo)


# ---------------------------------------------------------------------------
# kick power (docs/t1/44): p in [0, 1] commands the ball launch speed
# v0 = vmin + p * (vmax - vmin); the BT converts distance / arrival speed to p.

def kick_pow_target_speed(p, vmin, vmax):
    # type: (Tensor, float, float) -> Tensor
    return vmin + p * (vmax - vmin)


def update_kick_pow_adapt(lo, n_ev, n_ok, min_events, thr, step, lo_min):
    """Adaptive top-down power curriculum (exp power/kpx6). The frontier is p in [lo, lo + win); once it has
    min_events paid kicks, lo drops by `step` (floored at lo_min) when their ok rate (|v - v0| <= tol) is >= thr.
    The window restarts either way. Returns (lo, n_ev, n_ok, decided)."""
    if (n_ev < min_events):
        return lo, n_ev, n_ok, False
    if (float(n_ok) / float(n_ev) >= thr):
        lo = max(lo - step, lo_min)
    return lo, 0, 0, True


def update_kick_pow_adapt_bias(lo, n_ev, s_err, min_events, bias_tol, step, lo_min):
    """Ladder variant of update_kick_pow_adapt (exp power/kpf2): lo drops by `step` once the frontier's mean SIGNED
    speed error (peak - v0) over >= min_events paid kicks is within bias_tol. The exploration noise widens the spread
    of the kicks (training ok rate ~0.3 while the deterministic eval gives 0.6) but barely moves their mean.
    Returns (lo, n_ev, s_err, decided)."""
    if (n_ev < min_events):
        return lo, n_ev, s_err, False
    if (abs(float(s_err) / float(n_ev)) <= bias_tol):
        lo = max(lo - step, lo_min)
    return lo, 0, 0.0, True


def compute_kick_pow_obs(p, p_slot4=False):
    # type: (Tensor, bool) -> Tensor
    """Power block in the 5-float steering slots: [0, 0, p, -1, 0]. The (0, 0) direction and the -1 flag never
    occur in the nav layout [unit dir, |v|, cos, sin] (unit dir) nor in the dribble layout [dir, |v|, 1, 0];
    an all-zero block is the legacy kick (goal, full power). p_slot4 (exp power/kpx5) repeats p in the last slot:
    [0, 0, p, -1, p], an unsaturated copy of p for a warm-start whose frozen normalizer saturates slot 2."""
    z = torch.zeros_like(p)
    last = p if p_slot4 else z
    return torch.stack([z, z, p, -torch.ones_like(p), last], dim=-1)


def step_kick_pow(active, kick_event, ball_speed, ball_dir_xy, tgt_dir_xy, p, n, peak, derr, paid, paid_t,
                  dt, window_steps, vmin, vmax, sig_a, sig_b, dir_sig_deg, retouch_s, tail_w=0.0, tail_s=2.0):
    # type: (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, float, int, float, float, float, float, float, float, float, float) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
    """One step of the power-kick event logic (pure; the env stores the state).

    State per env: n = steps since the first kick event (-1 = none yet), peak = ball peak speed in the window,
    derr = direction error (deg) at the peak, paid, paid_t = time since payment.
    The window opens on the first kick event; after window_steps steps the event is paid once:
      r_speed = exp(-((peak - v0) / (sig_a + sig_b * v0))^2) + tail_w * exp(-|peak - v0| / tail_s), r_dir = exp(-(derr / dir_sig_deg)^2).
    tail_w > 0 adds a heavy-tailed (Laplace) term so the speed reward keeps a gradient far from v0 (default 0: unchanged).
    A kick event within retouch_s after the payment counts as a retouch (penalty term = 1 per event).
    tgt_dir_xy is the ball->target direction at the first contact (any norm); ball_dir_xy the ball velocity.
    Returns (n, peak, derr, paid, paid_t, r_speed, r_dir, r_retouch, pay, err) with err = peak - v0 on pay."""
    start = active & kick_event & (n < 0) & ~paid
    n = torch.where(start, torch.zeros_like(n), n)
    inwin = active & (n >= 0) & ~paid
    bn = torch.linalg.norm(ball_dir_xy, dim=-1).clamp_min(1.0e-6)
    tn = torch.linalg.norm(tgt_dir_xy, dim=-1).clamp_min(1.0e-6)
    cos = ((ball_dir_xy * tgt_dir_xy).sum(-1) / (bn * tn)).clamp(-1.0, 1.0)
    ang = torch.rad2deg(torch.acos(cos))
    better = inwin & (ball_speed > peak)
    peak = torch.where(better, ball_speed, peak)
    derr = torch.where(better, ang, derr)
    pay = inwin & (n >= window_steps)
    v0 = kick_pow_target_speed(p, vmin, vmax)
    err = peak - v0
    sig = sig_a + sig_b * v0
    r_speed = pay.float() * (torch.exp(-torch.square(err / sig)) + tail_w * torch.exp(-torch.abs(err) / tail_s))
    r_dir = pay.float() * torch.exp(-torch.square(derr / dir_sig_deg))
    was_paid = paid
    paid = paid | pay
    paid_t = torch.where(pay, torch.zeros_like(paid_t), torch.where(was_paid, paid_t + dt, paid_t))
    n = torch.where(inwin & ~pay, n + 1, n)
    r_retouch = (active & was_paid & kick_event & (paid_t < retouch_s)).float()
    err = torch.where(pay, err, torch.zeros_like(err))
    return n, peak, derr, paid, paid_t, r_speed, r_dir, r_retouch, pay, err
