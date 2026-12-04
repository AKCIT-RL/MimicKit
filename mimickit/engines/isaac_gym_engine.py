import isaacgym.gymapi as gymapi
import isaacgym.gymtorch as gymtorch

import numpy as np
import os
import re
import sys
import torch
import time

import engines.engine as engine
import engines.isaac_gym_recorder as isaac_gym_recorder
from util.logger import Logger
import util.booster_terrain as booster_terrain
import util.terrain_util as terrain_util
import util.torch_util as torch_util
import util.actuator_util as actuator_util

def str_to_key_code(key_str):
    key_str = key_str.upper()

    if (key_str == "ESC"):
        key_name = "KEY_ESCAPE"
    elif (key_str == "RETURN"):
        key_name = "KEY_ENTER"
    elif (key_str == "DELETE"):
        key_name = "KEY_DEL"
    else:
        key_name = "KEY_" + key_str
    
    key_code = getattr(gymapi.KeyboardInput, key_name)
    return key_code

class AssetCfg():
    def __init__(self, asset_file, fix_root):
        self.asset_file = asset_file
        self.fix_root = fix_root
        return
    
    def __hash__(self):
        values = (self.asset_file, self.fix_root)
        asset_hash = hash(values)
        return asset_hash
    
    def __eq__(self, other):
        same = self.asset_file == other.asset_file
        same &= self.fix_root == other.fix_root
        return same


class IsaacGymEngine(engine.Engine):
    def __init__(self, config, num_envs, device, visualize, record_video=False):
        super().__init__(visualize=visualize)
        self._device = device
        self._num_envs = num_envs
        self._asset_cache = dict()
        
        self._gym = gymapi.acquire_gym()
        
        sim_freq = config.get("sim_freq", 60)
        control_freq = config.get("control_freq", 10)
        assert(sim_freq >= control_freq and sim_freq % control_freq == 0), \
            "Simulation frequency must be a multiple of the control frequency"

        if (visualize):
            record_video = False

        self._timestep = 1.0 / control_freq
        self._sim_steps = int(sim_freq / control_freq)
        sim_timestep = 1.0 / sim_freq
        # PhysX TGS iterations; the defaults are the values hardcoded before
        # 2026-10-25 (booster_gym, validated on the robot, uses 4/1 at 500 Hz)
        self._physx_pos_iters = int(config.get("physx_position_iterations", 4))
        self._physx_vel_iters = int(config.get("physx_velocity_iterations", 0))
        # PhysX friction patching; None = Isaac Gym's defaults (0.025 / 0.04 m),
        # i.e. unchanged for every config written before 2026-10-25
        self._physx_friction_corr = config.get("physx_friction_correlation_distance", None)
        self._physx_friction_offset = config.get("physx_friction_offset_threshold", None)
        self._sim = self._create_simulator(sim_timestep, visualize, record_video)

        self._ground_contact_height = config.get("ground_contact_height", 0.3)
        self._ground_config = config.get("ground", None)
        self._env_spacing = config["env_spacing"]
        self._envs = []
        self._obj_types = []

        if ("control_mode" in config):
            self._control_mode = engine.ControlMode[config["control_mode"]]
        else:
            self._control_mode = engine.ControlMode.none

        # motor model for pd_explicit (n2k C5, 2026-11-26; default off = the constant torque clip, bit-identical):
        #   motor_vmax: per-dof no-load speed (rad/s) of the object whose dof count matches -> linear torque-speed curve
        #   motor_vmax_scale_range / motor_effort_scale_range: per-env U(lo, hi) scale of vmax / of the torque limit,
        #   drawn once at _build_control_tensors with motor_seed (supply sag, heat, unit spread)
        self._motor_vmax_cfg = config.get("motor_vmax", None)
        self._motor_vmax_scale_range = [float(v) for v in config.get("motor_vmax_scale_range", [1.0, 1.0])]
        self._motor_effort_scale_range = [float(v) for v in config.get("motor_effort_scale_range", [1.0, 1.0])]
        self._motor_seed = int(config.get("motor_seed", 1))
        self._motor_curve_on = False
        self._position_stiffness = config.get("position_stiffness", None)
        self._position_damping = config.get("position_damping", None)
        if ((self._position_stiffness is None) != (self._position_damping is None)):
            raise ValueError("position_stiffness and position_damping must be configured together")
        if (self._position_stiffness is not None):
            if (self._position_stiffness <= 0 or self._position_damping <= 0):
                raise ValueError("Position stiffness and damping overrides must be positive")

        self._obj_kp = [[] for i in range(num_envs)]
        self._obj_kd = [[] for i in range(num_envs)]
        self._obj_torque_lim = [[] for i in range(num_envs)]

        # Table 2 action delay, off unless set_action_delay() is called
        self._action_delay_w = None
        self._prev_dof_cmd = None

        self._build_ground()

        if (visualize):
            self._build_viewer()
            self._keyboard_callbacks = dict()

        if (record_video):
            self._recording = False
            self._build_video_recorder()

        return

    def get_name(self):
        return "isaac_gym"
    
    def create_env(self):
        env_spacing = self._get_env_spacing() / 2.0
        num_envs = self.get_num_envs()
        num_env_per_row = int(np.sqrt(num_envs))

        lower = gymapi.Vec3(-env_spacing, -env_spacing, 0.0)
        upper = gymapi.Vec3(env_spacing, env_spacing, env_spacing)
        env_ptr = self._gym.create_env(self._sim, lower, upper, num_env_per_row)

        env_id = len(self._envs)
        assert(env_id < self.get_num_envs())
        
        self._envs.append(env_ptr)
        self._obj_types.append([])

        return env_id
    
    def initialize_sim(self):
        self._gym.prepare_sim(self._sim)
        self._build_sim_tensors()
        self._refresh_sim_tensors()
        return
    
    def step(self):
        self._update_reset_objs()
        self._apply_cmd()

        if (self.enabled_record_video() and self._recording):
            self._video_recorder.capture_frame()

        if (self._action_delay_w is None):
            for i in range(self._sim_steps):
                self._pre_sim_step()
                self._sim_step()
        else:
            # Table 2 action delay: the joint target is held across the control
            # step, so a sub-step delay is applied by blending this step's
            # command with the previous one, substep by substep.
            curr_cmd = self._dof_cmd_raw.clone()
            for i in range(self._sim_steps):
                w = self._action_delay_w[:, i].unsqueeze(-1)
                self._dof_cmd_raw[:] = w * curr_cmd + (1.0 - w) * self._prev_dof_cmd
                # pos/vel drives are PhysX's: the blended target only reaches
                # them through set_dof_*_target_tensor, so it is re-sent every
                # substep. Without this the blend was inert in pos mode -- a
                # 30 ms delay gave a bit-identical rollout (docs/t1/16 sec. 7).
                # A no-op for torque/pd_explicit, which read _dof_cmd_raw in
                # _pre_sim_step.
                self._apply_cmd()
                self._pre_sim_step()
                self._sim_step()
            self._dof_cmd_raw[:] = curr_cmd
            self._prev_dof_cmd[:] = curr_cmd

        self._refresh_sim_tensors()
        return

    def create_obj(self, env_id, obj_type, asset_file, name, is_visual=False, enable_self_collisions=True, 
                     fix_root=False, start_pos=None, start_rot=None,
                     color=None, disable_motors=False):
        segmentation_id = 0

        _, file_ext = os.path.splitext(asset_file)
        assert(file_ext == ".xml"), "Unsupported asset format for Isaac Gym: {:s}".format(file_ext)

        start_pose = gymapi.Transform()

        if (start_pos is not None):
            start_pose.p = gymapi.Vec3(start_pos[0], start_pos[1], start_pos[2])
        else:
            start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)

        if (start_rot is not None):
            start_pose.r = gymapi.Quat(start_rot[0], start_rot[1], start_rot[2], start_rot[3])
        else:
            start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)
            
        if (is_visual):
            num_envs = self.get_num_envs()
            col_group = num_envs + env_id
        else:
            col_group = env_id

        if (enable_self_collisions):
            col_filter = 0
        else:
            col_filter = 1
            
        env_ptr = self.get_env(env_id)
        asset = self._load_asset(asset_file, fix_root)
        obj_id = self._gym.create_actor(env_ptr, asset, start_pose, name, col_group, col_filter, segmentation_id)
        if (enable_self_collisions and not is_visual):
            self._apply_mjcf_excludes(env_ptr, obj_id, asset_file)
        
        if (self._enable_dof_force_sensors()):
            self._gym.enable_actor_dof_force_sensors(env_ptr, obj_id)

        if (disable_motors):
            control_mode = engine.ControlMode.none
        else:
            control_mode = self.get_control_mode()

        dof_props = self._gym.get_actor_dof_properties(env_ptr, obj_id)
        if (control_mode == engine.ControlMode.pos and self._position_stiffness is not None):
            dof_props["stiffness"][:] = self._position_stiffness
            dof_props["damping"][:] = self._position_damping

        kp = dof_props["stiffness"]
        kd = dof_props["damping"]
        
        actuator_props = self._gym.get_actor_actuator_properties(env_ptr, obj_id)
        motor_efforts = [prop.motor_effort for prop in actuator_props]
        torque_lim = np.array(motor_efforts)
        
        if (control_mode == engine.ControlMode.none):
            kp = np.zeros_like(kp)
            kd = np.zeros_like(kd)

        self._obj_kp[env_id].append(torch.tensor(kp, device=self._device, dtype=torch.float32))
        self._obj_kd[env_id].append(torch.tensor(kd, device=self._device, dtype=torch.float32))
        self._obj_torque_lim[env_id].append(torch.tensor(torque_lim, device=self._device, dtype=torch.float32))
        assert(obj_id == len(self._obj_kp[env_id]) - 1)
        assert(obj_id == len(self._obj_kd[env_id]) - 1)
        assert(obj_id == len(self._obj_torque_lim[env_id]) - 1)

        drive_mode = self._control_mode_to_drive_mode(control_mode)
        dof_props["driveMode"] = drive_mode
        self._modify_control_mode_dof_props(control_mode, dof_props)

        self._gym.set_actor_dof_properties(env_ptr, obj_id, dof_props)

        if (color is not None):
            num_bodies = self.get_obj_num_bodies(obj_id)
            for b in range(num_bodies):
                self.set_body_color(env_id, obj_id, b, color)

        self._obj_types[env_id].append(obj_type)

        return obj_id
        
    def set_cmd(self, obj_id, cmd):
        if (self._has_dof()):
            obj_cmd = self._obj_dof_cmd[obj_id]
            obj_cmd[:] = cmd
        return
    
    def set_camera_pose(self, pos, look_at):
        self._gym.viewer_camera_look_at(self._viewer, None, 
                                      gymapi.Vec3(pos[0], pos[1], pos[2]),
                                      gymapi.Vec3(look_at[0], look_at[1], look_at[2]))
        return
    
    def get_camera_pos(self):
        cam_trans = self._gym.get_viewer_camera_transform(self._viewer, None)
        cam_pos = np.array([cam_trans.p.x, cam_trans.p.y, cam_trans.p.z])
        return cam_pos
    
    def get_camera_dir(self):
        cam_trans = self._gym.get_viewer_camera_transform(self._viewer, None)
        cam_rot = torch.tensor([cam_trans.r.x, cam_trans.r.y, cam_trans.r.z, cam_trans.r.w], device="cpu")
        ref_dir = torch.tensor([0.0, 0.0, 1.0], device="cpu")
        cam_dir = torch_util.quat_rotate(cam_rot, ref_dir)
        cam_dir = cam_dir.numpy()
        return cam_dir
    
    def render(self):
        self._process_gui_events()

        # fetch results
        if (self._device != "cpu"):
            self._gym.fetch_results(self._sim, True)
        
        self._gym.step_graphics(self._sim)
        self._gym.draw_viewer(self._viewer, self._sim, True)
        self._gym.clear_lines(self._viewer)

        # Wait for dt to elapse in real time.
        # This synchronizes the physics simulation with the rendering rate.
        self._gym.sync_frame_time(self._sim)
        
        super().render()
        return
    
    def get_timestep(self):
        return self._timestep
    
    def get_sim_timestep(self):
        sim_params = self._gym.get_sim_params(self._sim)
        return sim_params.dt

    def get_num_sim_steps(self):
        return self._sim_steps

    def get_num_envs(self):
        return self._num_envs
    
    def get_gravity(self):
        sim_params = self._gym.get_sim_params(self._sim)
        gravity = sim_params.gravity
        gravity = np.array([gravity.x, gravity.y, gravity.z])
        return gravity
    
    def get_objs_per_env(self):
        return self._objs_per_env
    
    def get_root_pos(self, obj_id):
        return self._root_pos[..., obj_id, :]
    
    def get_root_rot(self, obj_id):
        return self._root_rot[..., obj_id, :]
    
    def get_root_vel(self, obj_id):
        return self._root_vel[..., obj_id, :]
    
    def get_root_ang_vel(self, obj_id):
        return self._root_ang_vel[..., obj_id, :]
    
    def get_dof_pos(self, obj_id):
        return self._obj_dof_pos[obj_id]
    
    def get_dof_vel(self, obj_id):
        return self._obj_dof_vel[obj_id]
    
    def get_dof_forces(self, obj_id):
        if (self._enable_dof_force_sensors()):
            return self._obj_dof_forces[obj_id]
        return self._calc_obj_applied_torque(obj_id)

    def _calc_obj_applied_torque(self, obj_id):
        # Isaac Lab parity (articulation.data.applied_torque) with the dof force sensors off:
        # torque/pd_explicit -> the clipped torque last sent to PhysX (last substep);
        # pos -> the drive's PD law at the current state clipped by the effort, which is what
        #        Lab's ImplicitActuator reports (PhysX does not expose the drive torque);
        # other modes -> zeros.
        if (self._control_mode in (engine.ControlMode.torque, engine.ControlMode.pd_explicit)):
            return self._obj_applied_torque[obj_id]
        elif (self._control_mode == engine.ControlMode.pos):
            dof_pos = self._obj_dof_pos[obj_id]
            dof_vel = self._obj_dof_vel[obj_id]
            tau = self._obj_kp[obj_id] * (self._obj_dof_cmd[obj_id] - dof_pos) - self._obj_kd[obj_id] * dof_vel
            lim = self._obj_torque_lim[obj_id]
            return torch.clip(tau, -lim, lim)
        return torch.zeros_like(self._obj_dof_pos[obj_id])
    
    def get_body_pos(self, obj_id):
        return self._obj_body_pos[obj_id]
    
    def get_body_rot(self, obj_id):
        return self._obj_body_rot[obj_id]
    
    def get_body_vel(self, obj_id):
        return self._obj_body_vel[obj_id]
    
    def get_body_ang_vel(self, obj_id):
        return self._obj_body_ang_vel[obj_id]
    
    def get_contact_forces(self, obj_id):
        return self._obj_contact_forces[obj_id]
    
    def get_ground_contact_forces(self, obj_id):
        ground_forces = self._obj_contact_forces[obj_id].clone()
        body_pos = self.get_body_pos(obj_id)

        body_height = body_pos[..., 2]
        above_ground = body_height > self._ground_contact_height
        ground_forces[above_ground, :] = 0.0

        return ground_forces
    
    def set_root_pos(self, env_id, obj_id, root_pos):
        if (env_id is None):
            self._root_pos[:, obj_id, :] = root_pos
        else:
            self._root_pos[env_id, obj_id, :] = root_pos

        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_rot(self, env_id, obj_id, root_rot):
        if (env_id is None):
            self._root_rot[:, obj_id, :] = root_rot
        else:
            self._root_rot[env_id, obj_id, :] = root_rot
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_vel(self, env_id, obj_id, root_vel):
        if (env_id is None):
            self._root_vel[:, obj_id, :] = root_vel
        else:
            self._root_vel[env_id, obj_id, :] = root_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_root_ang_vel(self, env_id, obj_id, root_ang_vel):
        if (env_id is None):
            self._root_ang_vel[:, obj_id, :] = root_ang_vel
        else:
            self._root_ang_vel[env_id, obj_id, :] = root_ang_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_dof_pos(self, env_id, obj_id, dof_pos):
        if (env_id is None):
            self._obj_dof_pos[obj_id][:] = dof_pos
        else:
            self._obj_dof_pos[obj_id][env_id, :] = dof_pos
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_dof_vel(self, env_id, obj_id, dof_vel):
        if (env_id is None):
            self._obj_dof_vel[obj_id][:] = dof_vel
        else:
            self._obj_dof_vel[obj_id][env_id, :] = dof_vel
        
        self._flag_obj_needs_reset(env_id, obj_id)
        return
    
    def set_body_pos(self, env_id, obj_id, body_pos):
        if (env_id is None):
            self._obj_body_pos[obj_id][:] = body_pos
        else:
            self._obj_body_pos[obj_id][env_id, :] = body_pos

        # don't need to flag reset after setting body states since those 
        # do not directly affect the simulator
        return
    
    def set_body_rot(self, env_id, obj_id, body_rot):
        if (env_id is None):
            self._obj_body_rot[obj_id][:] = body_rot
        else:
            self._obj_body_rot[obj_id][env_id, :] = body_rot
        return
    
    def set_body_vel(self, env_id, obj_id, body_vel):
        if (env_id is None):
            self._obj_body_vel[obj_id][:] = body_vel
        else:
            self._obj_body_vel[obj_id][env_id, :] = body_vel
        return
    
    def set_body_ang_vel(self, env_id, obj_id, body_ang_vel):
        if (env_id is None):
            self._obj_body_ang_vel[obj_id][:] = body_ang_vel
        else:
            self._obj_body_ang_vel[obj_id][env_id, :] = body_ang_vel
        return
    
    def set_body_forces(self, env_id, obj_id, body_id, forces):
        if (env_id is None):
            self._obj_body_forces[obj_id][:, body_id, :] = forces
        else:
            self._obj_body_forces[obj_id][env_id, body_id, :] = forces

        if (env_id is None or len(env_id) > 0):
            self._has_body_forces = True
        return

    def set_body_wrench(self, env_id, obj_id, body_id, forces, torques):
        """World-frame force AND torque on one body (Isaac Lab API, used by task_soccer_env pushes).
        Gym clears the wrench after each step; the soccer env re-issues it every control step while a
        push is active, so the applied wrench matches Lab's (kept until overwritten)."""
        self.set_body_forces(env_id, obj_id, body_id, forces)
        self.set_body_torques(env_id, obj_id, body_id, torques)
        return

    def set_body_torques(self, env_id, obj_id, body_id, torques):
        """Same contract as set_body_forces (world frame, every substep of the
        coming step, cleared after it)."""
        if (env_id is None):
            self._obj_body_torques[obj_id][:, body_id, :] = torques
        else:
            self._obj_body_torques[obj_id][env_id, body_id, :] = torques

        if (env_id is None or len(env_id) > 0):
            self._has_body_forces = True
            self._has_body_torques = True
        return
    
    def get_obj_torque_limits(self, env_id, obj_id):
        return self._obj_torque_lim[obj_id][env_id].cpu().numpy()
    
    def get_obj_dof_limits(self, env_id, obj_id):
        env_ptr = self.get_env(env_id)
        dof_props = self._gym.get_actor_dof_properties(env_ptr, obj_id)
        dof_low = dof_props["lower"]
        dof_high = dof_props["upper"]

        low_arr = np.asarray(dof_low)
        high_arr = np.asarray(dof_high)

        # Sanity checks per-DOF - raise exceptions for bad limits
        threshold = 1e8
        for i, (l, h) in enumerate(zip(low_arr, high_arr)):
            # both bounds zero
            if l == 0 and h == 0:
                raise ValueError(f"Env {env_id} Obj {obj_id} DoF {i}: both lower and upper limits are 0.0 — this may indicate a fixed joint or missing limits. Either upper or lower limit must be non-zero for all DoFs.")

            # infinite or NaN bounds
            if not np.isfinite(l) or not np.isfinite(h):
                raise ValueError(f"Env {env_id} Obj {obj_id} DoF {i}: invalid bound detected (lower={l}, upper={h}).")

            # extremely large magnitude bounds (likely a placeholder for +/-inf)
            if (abs(l) > threshold or abs(h) > threshold):
                raise ValueError(f"Env {env_id} Obj {obj_id} DoF {i}: invalid bound detected (lower={l}, upper={h}).")

        return dof_low, dof_high

    def get_obj_pd_gains(self, env_id, obj_id):
        kp = self._obj_kp[obj_id][env_id].cpu().numpy()
        kd = self._obj_kd[obj_id][env_id].cpu().numpy()
        return kp, kd
    
    def find_obj_body_id(self, obj_id, body_name):
        env_ptr = self.get_env(0)
        return self._gym.find_actor_rigid_body_index(env_ptr, obj_id, body_name, gymapi.DOMAIN_ACTOR)
    
    def get_env(self, env_id):
        return self._envs[env_id]
    
    def set_body_color(self, env_id, obj_id, body_id, color):
        env_ptr = self.get_env(env_id)
        self._gym.set_rigid_body_color(env_ptr, obj_id, body_id, gymapi.MESH_VISUAL,
                                       gymapi.Vec3(color[0], color[1], color[2]))
        return
    
    def get_obj_type(self, obj_id):
        return self._obj_types[0][obj_id]
    
    def get_obj_num_bodies(self, obj_id):
        env_ptr = self.get_env(0)
        num_bodies = self._gym.get_actor_rigid_body_count(env_ptr, obj_id)
        return num_bodies
    
    def get_obj_num_dofs(self, obj_id):
        env_ptr = self.get_env(0)
        num_dofs = self._gym.get_actor_dof_count(env_ptr, obj_id)
        return num_dofs
    
    def get_obj_body_names(self, obj_id):
        env_ptr = self.get_env(0)
        body_names = self._gym.get_actor_rigid_body_names(env_ptr, obj_id)
        return body_names
    
    def calc_obj_mass(self, env_id, obj_id):
        env_ptr = self.get_env(env_id)
        rb_props = self._gym.get_actor_rigid_body_properties(env_ptr, obj_id)
        total_mass = sum(rb.mass for rb in rb_props)
        return total_mass
    
    def get_control_mode(self):
        return self._control_mode
    
    def draw_lines(self, env_id, start_verts, end_verts, cols, line_width):
        env_ptr = self.get_env(env_id)
        num_lines = start_verts.shape[0]
        verts = np.concatenate([start_verts, end_verts], axis=-1)
        cols = cols[..., :3]
        
        self._gym.add_lines(self._viewer, env_ptr, num_lines, verts, cols)
        return
    
    def register_keyboard_callback(self, key_str, callback_func):
        assert(key_str not in self._keyboard_callbacks)

        key_code = str_to_key_code(key_str)
        self._gym.subscribe_viewer_keyboard_event(self._viewer, key_code, key_str)
        self._keyboard_callbacks[key_str] = callback_func
        return
    
    def get_gym(self):
        return self._gym
    
    def get_sim(self):
        return self._sim

    def enabled_record_video(self):
        return hasattr(self, "_video_recorder")

    def get_video_recording(self):
        return self._video_recorder.get_video()

    def start_video_recording(self):
        self._video_recorder.clear()
        self._recording = True
        return
    
    def stop_video_recording(self):
        self._recording = False
        return
    
    def _apply_mjcf_excludes(self, env_ptr, obj_id, asset_file):
        """Honour the MJCF <contact><exclude body1 body2> pairs of a self-colliding actor (Zvalley Z01, 2026-12-04).

        Isaac Gym's MJCF importer drops every exclude when the asset also has visual geoms (contype=0:
        "Could not create contact graph to compute collision filters"). They are applied here as shape filter
        bits instead: shapes of one actor collide only if (filter1 & filter2) == 0, so pair k sets bit k on the
        shapes of its two bodies (two bodies share a bit only if they form an excluded pair). Assets without
        excludes (T1, T2) are untouched. At most 32 pairs; parent-child pairs need no entry (PhysX never
        collides adjacent links).
        """
        pairs = self._mjcf_excludes(asset_file)
        if (len(pairs) == 0):
            return
        assert(len(pairs) <= 32), "{}: {} excluded pairs, at most 32 fit in the shape filter".format(asset_file, len(pairs))
        body_dict = self._gym.get_actor_rigid_body_dict(env_ptr, obj_id)
        shape_ranges = self._gym.get_actor_rigid_body_shape_indices(env_ptr, obj_id)
        props = self._gym.get_actor_rigid_shape_properties(env_ptr, obj_id)
        for k, (b1, b2) in enumerate(pairs):
            for b in (b1, b2):
                assert(b in body_dict), "{}: exclude body {} not in the actor".format(asset_file, b)
                r = shape_ranges[body_dict[b]]
                for i in range(r.start, r.start + r.count):
                    props[i].filter = int(props[i].filter) | (1 << k)
        self._gym.set_actor_rigid_shape_properties(env_ptr, obj_id, props)
        return

    def _mjcf_excludes(self, asset_file):
        if (not hasattr(self, "_mjcf_exclude_cache")):
            self._mjcf_exclude_cache = dict()
        if (asset_file not in self._mjcf_exclude_cache):
            import xml.etree.ElementTree as ET
            root = ET.parse(asset_file).getroot()
            pairs = [(e.get("body1"), e.get("body2")) for c in root.findall("contact") for e in c.findall("exclude")]
            self._mjcf_exclude_cache[asset_file] = pairs
        return self._mjcf_exclude_cache[asset_file]

    def _load_asset(self, file, fix_root):
        asset_cfg = AssetCfg(asset_file=file, fix_root=fix_root)

        if (asset_cfg in self._asset_cache):
            asset = self._asset_cache[asset_cfg]
        else:
            asset_options = gymapi.AssetOptions()
            asset_options.angular_damping = 0.01
            asset_options.max_linear_velocity = 1000.0
            asset_options.max_angular_velocity = 1000.0
            asset_options.fix_base_link = fix_root

            file_dir = os.path.dirname(file)
            file_name = os.path.basename(file)
            asset = self._gym.load_asset(self._sim, file_dir, file_name, asset_options)

            self._asset_cache[asset_cfg] = asset

        return asset
    
    def _build_ground(self):
        config = self._ground_config if (self._ground_config is not None) else dict()
        ground_type = config.get("type", "plane")
        static_friction = float(config.get("static_friction", 1.0))
        dynamic_friction = float(config.get("dynamic_friction", 1.0))
        restitution = float(config.get("restitution", 0.0))

        if (ground_type == "plane"):
            plane_params = gymapi.PlaneParams()
            plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
            plane_params.static_friction = static_friction
            plane_params.dynamic_friction = dynamic_friction
            plane_params.restitution = restitution
            self._gym.add_ground(self._sim, plane_params)
        elif (ground_type == "uneven"):
            self._build_uneven_ground(config, static_friction, dynamic_friction, restitution)
        elif (ground_type == "booster_trimesh"):
            self._build_booster_ground(config)
        else:
            raise ValueError("Unsupported ground type: {}".format(ground_type))
        return

    def _build_uneven_ground(self, config, static_friction, dynamic_friction, restitution):
        tile_centers = config.get("tile_centers", None)
        tile_size = config.get("tile_size", None)
        assert (tile_centers is not None and tile_size is not None), \
            "ground.tile_centers [N, 2] and ground.tile_size [2] (m) are required for " \
            "uneven ground; the soccer env injects them from its field grid"
        # per-tile amplitude/steps (ground.tile_levels, round-robin); without levels every tile
        # gets the base random_height/horizontal_scale, as before
        tile_cfgs = terrain_util.resolve_tile_configs(config, len(tile_centers))
        amplitude = max(terrain_util.tile_max_height(c) for c in tile_cfgs)

        # safety-net plane just below the deepest dip so nothing falls into
        # the void outside the tiled region
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.distance = amplitude  # plane at z = -amplitude
        plane_params.static_friction = static_friction
        plane_params.dynamic_friction = dynamic_friction
        plane_params.restitution = restitution
        self._gym.add_ground(self._sim, plane_params)

        # one small bumpy tile per env (border ring flattened to z = 0 so
        # seams are continuous); per-tile meshes keep the broadphase pair
        # count local instead of pairing one world-sized mesh with everything
        total_tris = 0
        for i, tile_center in enumerate(tile_centers):
            horizontal_scale = float(tile_cfgs[i]["horizontal_scale"])
            heights = terrain_util.build_tile(float(tile_size[0]), float(tile_size[1]), tile_cfgs[i])
            nx, ny = heights.shape
            x_offset = float(tile_center[0]) - 0.5 * (nx - 1) * horizontal_scale
            y_offset = float(tile_center[1]) - 0.5 * (ny - 1) * horizontal_scale
            verts, tris = terrain_util.heightfield_to_trimesh(heights, horizontal_scale,
                                                              x_offset=x_offset,
                                                              y_offset=y_offset)
            tm_params = gymapi.TriangleMeshParams()
            tm_params.nb_vertices = verts.shape[0]
            tm_params.nb_triangles = tris.shape[0]
            tm_params.static_friction = static_friction
            tm_params.dynamic_friction = dynamic_friction
            tm_params.restitution = restitution
            self._gym.add_triangle_mesh(self._sim, verts.flatten(), tris.flatten(), tm_params)
            total_tris += tris.shape[0]

        Logger.print("Built uneven ground: {:d} tiles of {:.0f}x{:.0f} m, +-{:.3f} m bumps, "
                     "{:d} triangles total".format(len(tile_centers), float(tile_size[0]),
                                                   float(tile_size[1]), amplitude, total_tris))
        return

    def _build_booster_ground(self, config):
        # Booster Gym's single shared map (util/booster_terrain.py): same
        # isaacgym generators, same parameters, same placement. Its own
        # friction/restitution keys (1.0 / 1.0 / 0.0 by default) apply.
        cfg = booster_terrain.resolve_config(config)
        hf = booster_terrain.build_heightfield(cfg)
        verts, tris = booster_terrain.heightfield_to_mesh(hf, cfg)
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = verts.shape[0]
        tm_params.nb_triangles = tris.shape[0]
        tm_params.transform.p.x = -cfg["border_size"]
        tm_params.transform.p.y = -cfg["border_size"]
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = cfg["static_friction"]
        tm_params.dynamic_friction = cfg["dynamic_friction"]
        tm_params.restitution = cfg["restitution"]
        self._gym.add_triangle_mesh(self._sim, verts.flatten(order="C"),
                                    tris.flatten(order="C"), tm_params)
        self._booster_ground = (cfg, hf)
        Logger.print("Built Booster Gym terrain: heightfield {}, {:d} triangles, "
                     "z range [{:.3f}, {:.3f}] m".format(hf.shape, tris.shape[0],
                                                         hf.min() * cfg["vertical_scale"],
                                                         hf.max() * cfg["vertical_scale"]))
        return

    def get_booster_ground(self):
        """(resolved terrain config, int16 heightfield), or None on other grounds."""
        return getattr(self, "_booster_ground", None)

    def set_obj_shape_props(self, env_id, obj_id, friction=None, restitution=None,
                            compliance=None, body_ids=None, torsion_friction=None, rolling_friction=None):
        env_ptr = self.get_env(env_id)
        props = self._gym.get_actor_rigid_shape_properties(env_ptr, obj_id)

        if (body_ids is None):
            shape_ids = range(len(props))
        else:
            shape_ids = self.get_obj_body_shape_ids(env_id, obj_id, body_ids)

        for i in shape_ids:
            p = props[i]
            if (friction is not None):
                p.friction = float(friction)
            if (restitution is not None):
                p.restitution = float(restitution)
            if (compliance is not None):
                p.compliance = float(compliance)
            # torsional resistance of a contact patch (PhysX). 2026-10-25: an
            # open-loop replay of MuJoCo targets showed the stance-leg hip yaw
            # turning ~2 deg more in Isaac than in MuJoCo within 5 steps, with
            # the swing leg identical (scripts/isaac_replay_targets.py).
            if (torsion_friction is not None):
                p.torsion_friction = float(torsion_friction)
            if (rolling_friction is not None):
                p.rolling_friction = float(rolling_friction)
        self._gym.set_actor_rigid_shape_properties(env_ptr, obj_id, props)
        return

    def get_obj_body_shape_ids(self, env_id, obj_id, body_ids):
        """Indices into the actor's rigid-shape list for the given bodies.

        Table 2 randomizes the FEET, not the whole robot, and the shape list is
        flat: without this mapping the friction of the torso and arms would be
        randomized too, which also changes how a fall behaves.
        """
        env_ptr = self.get_env(env_id)
        shape_indices = self._gym.get_actor_rigid_body_shape_indices(env_ptr, obj_id)

        shape_ids = []
        for body_id in body_ids:
            entry = shape_indices[int(body_id)]
            shape_ids.extend(range(entry.start, entry.start + entry.count))
        return shape_ids

    def scale_obj_pd_gains(self, env_id, obj_id, kp_scales, kd_scales):
        """Scale this env's motor gains in place (Table 2).

        Must be called AFTER initialize_sim: _obj_kp/_obj_kd only become views
        of the [num_envs, total_dofs] tensors in _build_control_tensors. The
        pd_explicit loop reads those tensors; the pos/vel drives are PhysX's
        and are rewritten below.
        """
        kp = self._obj_kp[obj_id]
        kd = self._obj_kd[obj_id]
        assert torch.is_tensor(kp), \
            "scale_obj_pd_gains called before initialize_sim(); the gains are " \
            "still per-env python lists at this point"

        kp[env_id] *= torch.as_tensor(kp_scales, device=kp.device, dtype=kp.dtype)
        kd[env_id] *= torch.as_tensor(kd_scales, device=kd.device, dtype=kd.dtype)

        # In pos/vel mode the PD is PhysX's drive, configured once in
        # create_obj; the tensors above are read only by pd_explicit. Without
        # writing the drive the randomization was inert (docs/t1/16 sec. 7).
        if (self._control_mode in (engine.ControlMode.pos, engine.ControlMode.vel)):
            env_ptr = self.get_env(env_id)
            props = self._gym.get_actor_dof_properties(env_ptr, obj_id)
            if (self._control_mode == engine.ControlMode.pos):
                props["stiffness"][:] = kp[env_id].cpu().numpy()
            props["damping"][:] = kd[env_id].cpu().numpy()
            self._gym.set_actor_dof_properties(env_ptr, obj_id, props)
        return

    def set_obj_dof_friction(self, env_id, obj_id, friction):
        """Coulomb friction (Nm) per dof of one object in one env.

        Only the pd_explicit loop applies it. In pos/vel mode the PD is PhysX's
        drive and this tensor would never be read -- the same silent no-op the
        delay/kp-kd DR had until 2026-10-13 -- so a nonzero value is refused.
        """
        friction = torch.as_tensor(friction, device=self._device, dtype=torch.float32)
        if (torch.any(friction != 0.0)):
            assert self._control_mode == engine.ControlMode.pd_explicit, \
                "joint friction is applied only in control_mode pd_explicit, got {}".format(self._control_mode)
            self._has_dof_friction = True
        dof0 = int(sum(self.get_obj_num_dofs(i) for i in range(obj_id)))
        dof1 = dof0 + self.get_obj_num_dofs(obj_id)
        self._dof_friction_raw[env_id, dof0:dof1] = friction
        return

    def set_action_delay(self, delay_weights):
        num_envs = self.get_num_envs()
        weights = torch.as_tensor(delay_weights, device=self._device, dtype=torch.float32)
        assert weights.shape == (num_envs, self._sim_steps), \
            "action delay weights must be [num_envs, {}], got {}".format(
                self._sim_steps, tuple(weights.shape))

        self._action_delay_w = weights
        self._prev_dof_cmd = torch.zeros_like(self._dof_cmd_raw)
        self.reset_action_delay()
        return

    def reset_action_delay(self, env_ids=None):
        """Point the delayed command at the current joint positions.

        Without this an episode's first step would briefly replay the previous
        episode's command on that env, since the delay buffer knows nothing
        about episode boundaries. Holding the current pose is what a motor with
        no fresh command would do anyway (near-zero PD error).
        """
        if (self._action_delay_w is None):
            return
        dof_pos = self._dof_state[..., :, 0]
        if (env_ids is None):
            self._prev_dof_cmd[:] = dof_pos
        else:
            self._prev_dof_cmd[env_ids] = dof_pos[env_ids]
        return

    def scale_obj_masses(self, env_id, obj_id, mass_scales, com_offsets=None):
        env_ptr = self.get_env(env_id)
        props = self._gym.get_actor_rigid_body_properties(env_ptr, obj_id)
        assert (len(props) == len(mass_scales)), \
            "mass_scales has {:d} entries but obj {:d} has {:d} bodies".format(
                len(mass_scales), obj_id, len(props))
        for i in range(len(props)):
            props[i].mass *= float(mass_scales[i])
            if (com_offsets is not None):
                props[i].com.x += float(com_offsets[i][0])
                props[i].com.y += float(com_offsets[i][1])
                props[i].com.z += float(com_offsets[i][2])
        self._gym.set_actor_rigid_body_properties(env_ptr, obj_id, props, True)
        return

    def _create_simulator(self, sim_timestep, visualize, record_video):
        physics_engine = gymapi.SimType.SIM_PHYSX
        sim_params = self._build_sim_params(sim_timestep)

        compute_device_id = self._get_device_idx()
        if (visualize or record_video):
            graphics_device_id = compute_device_id
        else:
            graphics_device_id = -1

        sim = self._gym.create_sim(compute_device_id, graphics_device_id, 
                                   physics_engine, sim_params)
        assert(sim is not None), "Failed to create simulator."
        return sim

    def _apply_cmd(self):
        if (self._has_dof()):
            if (self._control_mode == engine.ControlMode.none):
                pass
            elif (self._control_mode == engine.ControlMode.pos):
                cmd_buf = self._get_dof_cmd_buf()
                cmd_tensor = gymtorch.unwrap_tensor(cmd_buf)
                self._gym.set_dof_position_target_tensor(self._sim, cmd_tensor)

            elif (self._control_mode == engine.ControlMode.vel):
                cmd_buf = self._get_dof_cmd_buf()
                cmd_tensor = gymtorch.unwrap_tensor(cmd_buf)
                self._gym.set_dof_velocity_target_tensor(self._sim, cmd_tensor)
                
            elif (self._control_mode == engine.ControlMode.torque):
                pass
            elif (self._control_mode == engine.ControlMode.pd_explicit):
                pass
            else:
                assert(False), "Unsupported control mode: {}".format(self._control_mode)
        return

    def _pre_sim_step(self):
        if (self._control_mode == engine.ControlMode.pd_explicit):
            self._gym.refresh_dof_state_tensor(self._sim)

        if (self._control_mode == engine.ControlMode.torque):
            cmd_buf = self._get_dof_cmd_buf()
            self._set_actuation_torque(cmd_buf)

        elif (self._control_mode == engine.ControlMode.pd_explicit):
            torque = self._calc_pd_explicit_torque()
            self._set_actuation_torque(torque)

        if (self._has_body_forces):
            self._gym.apply_rigid_body_force_tensors(self._sim, gymtorch.unwrap_tensor(self._body_forces_raw), 
                                                     # None unless a torque was set, so the
                                                     # force-only callers make the same call
                                                     gymtorch.unwrap_tensor(self._body_torques_raw)
                                                     if self._has_body_torques else None,
                                                     gymapi.CoordinateSpace.GLOBAL_SPACE)
        return

    def _sim_step(self):
        self._gym.simulate(self._sim)
        return

    def _set_actuation_torque(self, torque):
        if (self._motor_curve_on):        # n2k C5: torque-speed curve (pd_explicit only, see _build_motor_model)
            lim = actuator_util.motor_torque_limit(torque, self._dof_state[..., :, 1], self._motor_torque_lim_raw,
                                                   self._motor_vmax_raw)
            torque_clip = torch.clamp(torque, -lim, lim)
        else:
            torque_clip = torch.clip(torque, -self._torque_lim_raw, self._torque_lim_raw)
        self._applied_torque_raw[:] = torque_clip  # read by get_dof_forces
        torque_tensor = gymtorch.unwrap_tensor(torque_clip)
        self._gym.set_dof_actuation_force_tensor(self._sim, torque_tensor)
        return
    
    def _flag_obj_needs_reset(self, env_id, obj_id):
        if (env_id is None):
            self._objs_need_reset[:, obj_id] = True
        elif (len(env_id) > 0):
            self._objs_need_reset[env_id, obj_id] = True
        return
    
    def _update_reset_objs(self):
        obj_ids = self._need_reset_buf.nonzero(as_tuple=False)
        obj_ids = obj_ids.type(torch.int32).flatten()

        if (len(obj_ids) > 0):
            self._gym.set_actor_root_state_tensor_indexed(self._sim,
                                                         gymtorch.unwrap_tensor(self._root_state_raw),
                                                         gymtorch.unwrap_tensor(obj_ids), len(obj_ids))
            if (self._has_dof()):
                has_dof = self._obj_dof_dims[obj_ids.type(torch.long)] > 0
                dof_obj_ids = obj_ids[has_dof]
                
                if (dof_obj_ids.shape[0] > 0):
                    self._gym.set_dof_state_tensor_indexed(self._sim,
                                                        gymtorch.unwrap_tensor(self._dof_state_raw),
                                                        gymtorch.unwrap_tensor(dof_obj_ids), len(dof_obj_ids))
                    
                    dof_pos = self._dof_state_raw[..., :, 0]
                    dof_pos = dof_pos.contiguous()
                    self._gym.set_dof_position_target_tensor_indexed(self._sim,
                                                        gymtorch.unwrap_tensor(dof_pos),
                                                        gymtorch.unwrap_tensor(dof_obj_ids), len(dof_obj_ids))

            self._objs_need_reset[:] = False
        return
    
    def _refresh_sim_tensors(self):
        if (self._device == "cpu"):
            self._gym.fetch_results(self._sim, True)
        
        self._gym.refresh_dof_state_tensor(self._sim)
        self._gym.refresh_actor_root_state_tensor(self._sim)
        self._gym.refresh_rigid_body_state_tensor(self._sim)

        self._gym.refresh_force_sensor_tensor(self._sim)
        self._gym.refresh_net_contact_force_tensor(self._sim)
        
        if self._enable_dof_force_sensors():
            self._gym.refresh_dof_force_tensor(self._sim)
            
        if (self._has_body_forces):
            self._body_forces_raw[:] = 0.0
            if (self._has_body_torques):
                self._body_torques_raw[:] = 0.0
            self._has_body_forces = False
            self._has_body_torques = False
        return
    
    def _control_mode_to_drive_mode(self, mode):
        if (mode == engine.ControlMode.none):
            drive_mode = gymapi.DOF_MODE_NONE
        elif (mode == engine.ControlMode.pos):
            drive_mode = gymapi.DOF_MODE_POS
        elif (mode == engine.ControlMode.vel):
            drive_mode = gymapi.DOF_MODE_VEL
        elif (mode == engine.ControlMode.torque):
            drive_mode = gymapi.DOF_MODE_EFFORT   
        elif (mode == engine.ControlMode.pd_explicit):
            drive_mode = gymapi.DOF_MODE_EFFORT 
        else:
            assert(False), "Unsupported control mode: {}".format(mode)
        return drive_mode
    
    def _build_sim_params(self, sim_timestep):
        sim_params = gymapi.SimParams()
        sim_params.substeps = 1
        sim_params.dt = sim_timestep
        sim_params.num_client_threads = 0
        
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity.x = 0
        sim_params.gravity.y = 0
        sim_params.gravity.z = -9.81
        
        sim_params.physx.num_threads = 4
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = self._physx_pos_iters
        sim_params.physx.num_velocity_iterations = self._physx_vel_iters
        if (self._physx_friction_corr is not None):
            sim_params.physx.friction_correlation_distance = float(self._physx_friction_corr)
        if (self._physx_friction_offset is not None):
            sim_params.physx.friction_offset_threshold = float(self._physx_friction_offset)
        sim_params.physx.contact_offset = 0.02
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.bounce_threshold_velocity = 0.2
        sim_params.physx.max_depenetration_velocity = 10.0
        sim_params.physx.default_buffer_size_multiplier = 10.0
        sim_params.physx.num_subscenes = 0
        sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024
        
        sim_params.flex.dynamic_friction = 1.0
        sim_params.flex.static_friction = 1.0
        sim_params.flex.num_inner_iterations = 10
        sim_params.flex.warm_start = 0.25

        if ("gpu" in self._device or "cuda" in self._device):
            sim_params.physx.use_gpu = True
            sim_params.use_gpu_pipeline = True
        elif ("cpu" in self._device):
            sim_params.physx.use_gpu = False
            sim_params.use_gpu_pipeline = False
        else:
            assert(False), "Unsupported simulation device: {}".format(self._device)

        return sim_params
    
    def _get_device_idx(self):
        re_idx = re.search(r"\d", self._device)
        if (re_idx is None):
            device_idx = 0
        else:
            num_idx = re_idx.start()
            device_idx = int(self._device[num_idx:])
        return device_idx
    
    def _modify_control_mode_dof_props(self, control_mode, dof_props):
        if (control_mode == engine.ControlMode.none):
            dof_props["stiffness"] = 0.0
            dof_props["damping"] = 0.0
        elif (control_mode == engine.ControlMode.pos):
            pass
        elif (control_mode == engine.ControlMode.vel):
            dof_props["stiffness"] = 0.0
        elif (control_mode == engine.ControlMode.torque):
            dof_props["stiffness"] = 0.0
            dof_props["damping"] = 0.0
        elif (control_mode == engine.ControlMode.pd_explicit):
            dof_props["stiffness"] = 0.0
            dof_props["damping"] = 0.0
        else:
            assert(False), "Unsupported control mode: {}".format(control_mode)
        return

    def _build_sim_tensors(self):
        root_state_tensor = self._gym.acquire_actor_root_state_tensor(self._sim)
        dof_state_tensor = self._gym.acquire_dof_state_tensor(self._sim)
        body_state_tensor = self._gym.acquire_rigid_body_state_tensor(self._sim)
        contact_force_tensor = self._gym.acquire_net_contact_force_tensor(self._sim)
        
        self._root_state_raw = gymtorch.wrap_tensor(root_state_tensor)
        self._dof_state_raw = gymtorch.wrap_tensor(dof_state_tensor)
        self._body_state_raw = gymtorch.wrap_tensor(body_state_tensor)
        self._contact_force_raw = gymtorch.wrap_tensor(contact_force_tensor)
        
        num_envs = self.get_num_envs()
        num_objs = self._root_state_raw.shape[0]
        self._objs_per_env = num_objs // num_envs

        root_state = self._root_state_raw.view([num_envs, self._objs_per_env, 
                                                self._root_state_raw.shape[-1]])
        
        self._root_state = root_state
        self._root_pos = root_state[..., 0:3]
        self._root_rot = root_state[..., 3:7]
        self._root_vel = root_state[..., 7:10]
        self._root_ang_vel = root_state[..., 10:13]

        if (self._dof_state_raw is not None):
            dofs_per_env = self._dof_state_raw.shape[0] // num_envs
            dof_state = self._dof_state_raw.view([num_envs, dofs_per_env, 2])
            self._dof_state = dof_state
            self._obj_dof_pos = []
            self._obj_dof_vel = []
            
            if self._enable_dof_force_sensors():
                dof_force_tensor = self._gym.acquire_dof_force_tensor(self._sim)
                self._dof_forces_raw = gymtorch.wrap_tensor(dof_force_tensor)
                dof_forces = self._dof_forces_raw.view([num_envs, dofs_per_env])
                self._obj_dof_forces = []

            dof_idx0 = 0
            for i in range(self._objs_per_env):
                obj_dof_dim = self.get_obj_num_dofs(i)
                dof_idx1 = dof_idx0 + obj_dof_dim
                obj_dof_pos = dof_state[..., dof_idx0:dof_idx1, 0]
                obj_dof_vel = dof_state[..., dof_idx0:dof_idx1, 1]

                self._obj_dof_pos.append(obj_dof_pos)
                self._obj_dof_vel.append(obj_dof_vel)
                
                if self._enable_dof_force_sensors():
                    obj_dof_force = dof_forces[..., dof_idx0:dof_idx1]
                    self._obj_dof_forces.append(obj_dof_force)

                dof_idx0 = dof_idx1

            self._build_control_tensors()
        
        else:
            self._dof_state_raw = None

        bodies_per_env = self._body_state_raw.shape[0] // num_envs
        body_state = self._body_state_raw.view([num_envs, bodies_per_env, 
                                                self._body_state_raw.shape[-1]])

        contact_forces = self._contact_force_raw.view([num_envs, bodies_per_env, 3])

        self._body_forces_raw = torch.zeros_like(self._body_state_raw[..., :3])
        body_forces = self._body_forces_raw.view([num_envs, bodies_per_env, 3])
        self._body_torques_raw = torch.zeros_like(self._body_forces_raw)
        body_torques = self._body_torques_raw.view([num_envs, bodies_per_env, 3])

        # Note: Careful when using these tensors in observations calculations
        # they are not updated immediately during episode resets, and are not valid
        # until the after the simulator as been updated for one timestep
        self._obj_body_pos = []
        self._obj_body_rot = []
        self._obj_body_vel = []
        self._obj_body_ang_vel = []
        self._obj_contact_forces = []
        self._obj_body_forces = []
        self._obj_body_torques = []
        self._has_body_forces = False
        self._has_body_torques = False

        body_idx0 = 0
        for obj_id in range(self._objs_per_env):
            num_bodies = self.get_obj_num_bodies(obj_id)
            body_idx1 = body_idx0 + num_bodies

            obj_body_pos = body_state[..., body_idx0:body_idx1, 0:3]
            obj_body_rot = body_state[..., body_idx0:body_idx1, 3:7]
            obj_body_vel = body_state[..., body_idx0:body_idx1, 7:10]
            obj_body_ang_vel = body_state[..., body_idx0:body_idx1, 10:13]
            obj_body_forces = body_forces[..., body_idx0:body_idx1, :]
            obj_body_torques = body_torques[..., body_idx0:body_idx1, :]
            obj_contact_forces = contact_forces[..., body_idx0:body_idx1, :]

            self._obj_body_pos.append(obj_body_pos)
            self._obj_body_rot.append(obj_body_rot)
            self._obj_body_vel.append(obj_body_vel)
            self._obj_body_ang_vel.append(obj_body_ang_vel)
            self._obj_body_forces.append(obj_body_forces)
            self._obj_body_torques.append(obj_body_torques)
            self._obj_contact_forces.append(obj_contact_forces)

            body_idx0 = body_idx1
        
        self._need_reset_buf = torch.zeros(num_objs, device=self._device, dtype=torch.bool)
        self._objs_need_reset = self._need_reset_buf.view((num_envs, self._objs_per_env))
        self._obj_dof_dims = self._build_obj_dof_dims()
        return
    
    def _build_control_tensors(self):
        self._kp_raw = [torch.cat(kp) for kp in self._obj_kp]
        self._kp_raw = torch.stack(self._kp_raw, dim=0)
        
        self._kd_raw = [torch.cat(kd) for kd in self._obj_kd]
        self._kd_raw = torch.stack(self._kd_raw, dim=0)
        
        self._torque_lim_raw = [torch.cat(lim) for lim in self._obj_torque_lim]
        self._torque_lim_raw = torch.stack(self._torque_lim_raw, dim=0)

        self._dof_cmd_raw = torch.zeros_like(self._kp_raw)
        self._applied_torque_raw = torch.zeros_like(self._kp_raw)
        # Coulomb joint friction (Nm) for pd_explicit; zeros = the plain PD.
        # Written per env by set_obj_dof_friction (Booster Gym randomizes it,
        # U(0, 2) Nm; real motors have it, PhysX and the MuJoCo deploy do not).
        self._dof_friction_raw = torch.zeros_like(self._kp_raw)
        self._has_dof_friction = False

        self._obj_kp = []
        self._obj_kd = []
        self._obj_torque_lim = []
        self._obj_dof_cmd = []
        self._obj_applied_torque = []

        dof_idx0 = 0
        objs_per_env = self.get_objs_per_env()

        for i in range(objs_per_env):
            obj_dof_dim = self.get_obj_num_dofs(i)
            dof_idx1 = dof_idx0 + obj_dof_dim
            obj_kp = self._kp_raw[..., dof_idx0:dof_idx1]
            obj_kd = self._kd_raw[..., dof_idx0:dof_idx1]
            obj_torque_lim = self._torque_lim_raw[..., dof_idx0:dof_idx1]
            obj_dof_cmd = self._dof_cmd_raw[..., dof_idx0:dof_idx1]

            self._obj_kp.append(obj_kp)
            self._obj_kd.append(obj_kd)
            self._obj_torque_lim.append(obj_torque_lim)
            self._obj_dof_cmd.append(obj_dof_cmd)
            self._obj_applied_torque.append(self._applied_torque_raw[..., dof_idx0:dof_idx1])

            dof_idx0 = dof_idx1

        self._build_motor_model()
        return

    def _build_motor_model(self):
        """n2k C5 motor model (see __init__): the per-env scaled torque limit and the per-env, per-dof vmax read by
        _set_actuation_torque. The nominal limits the env sees (get_obj_torque_limits) stay unchanged.
        No-op when nothing is configured."""
        eff_on = self._motor_effort_scale_range != [1.0, 1.0]
        if (self._motor_vmax_cfg is None and not eff_on):
            return
        assert self._control_mode == engine.ControlMode.pd_explicit, \
            "the motor model acts on the explicit PD only, got control_mode {}".format(self._control_mode)
        nd_cfg = None if self._motor_vmax_cfg is None else len(self._motor_vmax_cfg)
        objs = [i for i in range(self.get_objs_per_env())
                if self.get_obj_num_dofs(i) > 0 and (nd_cfg is None or self.get_obj_num_dofs(i) == nd_cfg)]
        assert len(objs) == 1, "motor model: expected one object with {} dofs, got {}".format(nd_cfg, objs)
        obj = objs[0]
        dof0 = int(sum(self.get_obj_num_dofs(i) for i in range(obj)))
        dof1 = dof0 + self.get_obj_num_dofs(obj)
        n = self.get_num_envs()
        gen = torch.Generator(device="cpu").manual_seed(self._motor_seed)
        def draw(rng):
            lo, hi = rng
            return (lo + (hi - lo) * torch.rand([n, 1], generator=gen)).to(self._device)
        eff_scale = draw(self._motor_effort_scale_range)
        self._motor_torque_lim_raw = self._torque_lim_raw.clone()
        self._motor_torque_lim_raw[:, dof0:dof1] *= eff_scale
        self._motor_vmax_raw = torch.full_like(self._torque_lim_raw, float("inf"))
        if (self._motor_vmax_cfg is not None):
            vmax = torch.tensor(self._motor_vmax_cfg, device=self._device, dtype=torch.float32)
            self._motor_vmax_raw[:, dof0:dof1] = vmax.unsqueeze(0) * draw(self._motor_vmax_scale_range)
        self._motor_curve_on = True
        print("n2k motor model: obj {} dofs [{}, {}), vmax {} x U{}, torque limit x U{} (seed {}), effort scale mean {:.3f}".format(
            obj, dof0, dof1, "off" if self._motor_vmax_cfg is None else "per-dof", self._motor_vmax_scale_range,
            self._motor_effort_scale_range, self._motor_seed, float(eff_scale.mean())))
        return
    
    def _build_obj_dof_dims(self):
        num_envs = self.get_num_envs()
        objs_per_env = self.get_objs_per_env()

        obj_dof_dims = torch.zeros(num_envs * objs_per_env, device=self._device, dtype=torch.int)
        env_obj_dof_dims = obj_dof_dims.view([num_envs, objs_per_env])

        for obj_id in range(objs_per_env):
            num_dofs = self.get_obj_num_dofs(obj_id)
            env_obj_dof_dims[:, obj_id] = num_dofs

        return obj_dof_dims
    
    def _enable_dof_force_sensors(self):
        enable_dof_force_sensors = False
        return (enable_dof_force_sensors and self._has_dof())
    
    def _has_dof(self):
        return self._dof_state_raw is not None

    def _get_env_spacing(self):
        return self._env_spacing

    def _get_dof_cmd_buf(self):
        return self._dof_cmd_raw
    
    def _calc_pd_explicit_torque(self):
        dof_pos = self._dof_state[..., :, 0]
        dof_vel = self._dof_state[..., :, 1]
        tar_dof = self._get_dof_cmd_buf()

        friction = self._dof_friction_raw if self._has_dof_friction else None
        return actuator_util.pd_explicit_torque(self._kp_raw, self._kd_raw, tar_dof, dof_pos, dof_vel,
                                                friction)
    
    def _build_viewer(self):
        # subscribe to keyboard shortcuts
        self._viewer = self._gym.create_viewer(self._sim, gymapi.CameraProperties())
        self._gym.subscribe_viewer_keyboard_event(self._viewer, gymapi.KEY_ESCAPE, "QUIT")

        # set the camera position based on up axis
        sim_params = self._gym.get_sim_params(self._sim)
        cam_pos = gymapi.Vec3(20.0, 25.0, 3.0)
        cam_target = gymapi.Vec3(10.0, 15.0, 0.0)

        self._gym.viewer_camera_look_at(self._viewer, None, cam_pos, cam_target)
        return
    
    def _process_gui_events(self):
        # check for window closed
        if (self._gym.query_viewer_has_closed(self._viewer)):
            sys.exit()

        # check for keyboard events
        for evt in self._gym.query_viewer_action_events(self._viewer):
            if (evt.value > 0):
                if (evt.action == "QUIT"):
                    sys.exit()
                elif (evt.action in self._keyboard_callbacks):
                    callback = self._keyboard_callbacks[evt.action]
                    callback()
        return

    def _build_video_recorder(self):
        self._video_recorder = isaac_gym_recorder.IsaacGymVideoRecorder(self)
        Logger.print("Video recording enabled")
        return