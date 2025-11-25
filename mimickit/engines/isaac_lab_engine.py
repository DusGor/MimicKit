import os

from isaaclab.app import AppLauncher

# launch omniverse app
# TODO: Have to add args for headless yes no (maybe see visualize param?)
app_launcher = AppLauncher()  # args_cli)
simulation_app = app_launcher.app

import torch

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, Articulation
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.utils.timer import Timer

import engines.engine as engine


@configclass
class MyEnvCfg(InteractiveSceneCfg):
    # TODO: maybe we only add the neccesities like dome light and ground floor and add the rest via create env?
    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg()
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/isaac-sim/src/MimicKit/data/assets/humanoid/from_isaaclab/humanoid.usda",
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1000.0,
                max_linear_velocity=1000,
                max_angular_velocity=1000,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # joint_pos={
            #     "joint1": 0.8,
            #     "joint2": 0.3,
            #     "joint3": -0.6,
            #     "joint4": 0.0,
            #     "joint5": -0.8,
            #     "joint6": -1.57,
            #     # hand
            #     "jif1": 0.0,
            #     "jif2": 0.4,
            #     "jif3": 0.4,
            #     "jif4": 0.0,
            #     "jmf1": 0.0,
            #     "jmf2": 0.4,
            #     "jmf3": 0.4,
            #     "jmf4": 0.0,
            #     "jpf1": 0.0,
            #     "jpf2": 0.4,
            #     "jpf3": 0.4,
            #     "jpf4": 0.0,
            #     "jth1": 1.3,
            #     "jth2": 0.0,
            #     "jth3": 0.2,
            #     "jth4": 0.0,
            # },
            pos=(0.0, 0.0, 0.0),
        ),
        actuators={
            "abdomen": ImplicitActuatorCfg(
                joint_names_expr=["abdomen_.*"],
                stiffness=2000.0,
                damping=16.0,
            ),
            # "allegro_hand_1": ImplicitActuatorCfg(
            #     joint_names_expr=["j.*f1"],
            #     stiffness=325.0,
            #     damping=20.0,
            # ),
            # "allegro_hand_2": ImplicitActuatorCfg(
            #     joint_names_expr=["j.*f2"],
            #     stiffness=425.0,
            #     damping=25.0,
            # ),
            # "allegro_hand_3": ImplicitActuatorCfg(
            #     joint_names_expr=["j.*f3"],
            #     stiffness=245.0,
            #     damping=15.0,
            # ),
            # "allegro_hand_4": ImplicitActuatorCfg(
            #     joint_names_expr=["j.*f4"],
            #     stiffness=1050.0,
            #     damping=65.0,
            # ),
            # "allegro_hand_thumb_1": ImplicitActuatorCfg(
            #     joint_names_expr=["jth1"],
            #     stiffness=100.0,
            #     damping=5.0,
            # ),
            # "allegro_hand_thumb_2": ImplicitActuatorCfg(
            #     joint_names_expr=["jth2"],
            #     stiffness=300.0,
            #     damping=15.0,
            # ),
            # "allegro_hand_thumb_3": ImplicitActuatorCfg(
            #     joint_names_expr=["jth3"],
            #     stiffness=1270.0,
            #     damping=100.0,
            # ),
            # "allegro_hand_thumb_4": ImplicitActuatorCfg(
            #     joint_names_expr=["jth4"],
            #     stiffness=1000.0,
            #     damping=50.0,
            # ),
        },
    )


class IsaacLabEngine(engine.Engine):
    def __init__(self, config, num_envs, device, visualize, control_mode=None):
        super().__init__()

        self._config = config
        self._num_envs = num_envs
        self._device = device
        self._visualize = visualize
        self._control_mode = control_mode

        self._asset_cache = dict()

        if control_mode is not None:
            self._control_mode = control_mode
        elif "control_mode" in config:
            self._control_mode = engine.ControlMode[config["control_mode"]]
        else:
            self._control_mode = engine.ControlMode.none

        self._actor_kp = [[] for i in range(num_envs)]
        self._actor_kd = [[] for i in range(num_envs)]
        self._actor_torque_lim = [[] for i in range(num_envs)]

        self._apply_forces_callback = None

        self.humanoid_body_names_xml = [
            "pelvis",
            "torso",
            "head",
            "right_upper_arm",
            "right_lower_arm",
            "right_hand",
            "left_upper_arm",
            "left_lower_arm",
            "left_hand",
            "right_thigh",
            "right_shin",
            "right_foot",
            "left_thigh",
            "left_shin",
            "left_foot",
        ]
        self.humanoid_joints_xml = [
            "root",
            "abdomen",
            "neck",
            "right_shoulder",
            "right_elbow",
            "right_hand",
            "left_shoulder",
            "left_elbow",
            "left_hand",
            "right_hip",
            "right_knee",
            "right_ankle",
            "left_hip",
            "left_knee",
            "left_ankle",
        ]

        self._sim_dt = 1 / float(self._config["sim_freq"])
        self._sim_steps = self._config["sim_substeps"]
        self._count = 0

    def create_env(self):  # type: ignore
        # Load kit helper
        sim_cfg = sim_utils.SimulationCfg(dt=self._sim_dt, device=self._device)
        self.sim = sim_utils.SimulationContext(sim_cfg)
        # Set main camera
        self.sim.set_camera_view(
            (5.5, 0.0, 1.8), (0.3, 0.0, 0.0)
        )  # eye and target positions

        # Design scene
        scene_cfg = MyEnvCfg(
            num_envs=self.get_num_envs(),
            env_spacing=self.get_env_spacing(),
            replicate_physics=False,
        )
        with Timer("[INFO] Time to create scene: "):
            self.scene = InteractiveScene(scene_cfg)

        # Play the simulator
        with Timer("[INFO] Time to reset the sim: "):
            self.sim.reset()

        # TODO: Create dictionary with actor ids and corresponding articulations?

        # * Step once to fill buffers
        # self.scene.write_data_to_sim()
        # perform step
        # self.sim.step(render=True)
        # # update buffers
        # sim_dt = self.sim.get_physics_dt()
        # self.scene.update(sim_dt)

        return self.get_num_envs()

    # TODO: pre_phsics and post_physics steps?
    def step(self):
        self._apply_cmd()

        for i in range(self._sim_steps):
            self._pre_sim_step()
            self._sim_step()

        self._refresh_sim_tensors()
        # self.scene.write_data_to_sim()

        # # perform step
        # self.sim.step(render=True)
        # # update robot buffers
        # # update buffers
        # self.scene.update(self._sim_dt)

        self._count += 1
        return

    def _has_dof(self):
        # TODO
        return True

    def _sim_step(self):
        self.scene.write_data_to_sim()
        self.sim.step(render=True)  # TODO: Render depends on config
        self.scene.update(self._sim_dt)
        return

    def set_cmd(self, actor_id, cmd):
        if self._has_dof():
            actor_cmd = self._actor_dof_cmd[actor_id]
            actor_cmd[:] = cmd
        return
        robot = self.get_actor(actor_id)
        robot.set_joint_position_target(cmd)
        return

    def _apply_cmd(self):
        if self._has_dof():
            robot = self.get_actor(0)
            if self._control_mode == engine.ControlMode.none:
                pass
            elif self._control_mode == engine.ControlMode.pos:
                cmd_buf = self._get_dof_cmd_buf()
                cmd_tensor = cmd_buf[..., : self.get_actor_dof_count(0, 0)]
                robot.set_joint_position_target(cmd_tensor)
            elif self._control_mode == engine.ControlMode.vel:
                cmd_buf = self._get_dof_cmd_buf()
                cmd_tensor = cmd_buf
                robot.set_joint_velocity_target(cmd_tensor)
            elif self._control_mode == engine.ControlMode.torque:
                pass
            elif self._control_mode == engine.ControlMode.pd_1d:
                pass
            else:
                assert False, "Unsupported control mode: {}".format(self._control_mode)

        return

    def _pre_sim_step(self):
        # TODO: Don't think we need this in IsaacLab?
        return

        # if (self._apply_forces_callback is not None
        #         or self._control_mode == engine.ControlMode.pd_1d):
        #         self._gym.refresh_dof_state_tensor(self._sim)

        #     if (self._apply_forces_callback is not None):
        #         self._apply_forces_callback()

        #     if (self._control_mode == engine.ControlMode.torque):
        #         cmd_buf = self._get_dof_cmd_buf()
        #         self._set_actuation_torque(cmd_buf)

        #     elif (self._control_mode == engine.ControlMode.pd_1d):
        #         torque = self._calc_pd_1d_torque()
        #         self._set_actuation_torque(torque)

        #     if (self._has_body_forces):
        #         self._gym.apply_rigid_body_force_tensors(self._sim, gymtorch.unwrap_tensor(self._body_forces_raw),
        #                                                 None, gymapi.CoordinateSpace.GLOBAL_SPACE)
        #     return

    def create_actor(  # type: ignore
        self,
        env_id,
        asset_file,
        name,
        is_visual=False,
        enable_self_collisions=True,
        fix_base=False,
        start_pos=None,
        start_rot=None,
        color=None,
        disable_motors=False,
    ):
        segmentation_id = 0

        # start_pose = gymapi.Transform()

        # if start_pos is not None:
        #     start_pose.p = gymapi.Vec3(start_pos[0], start_pos[1], start_pos[2])
        # else:
        #     start_pose.p = gymapi.Vec3(0.0, 0.0, 0.0)

        # if start_rot is not None:
        #     start_pose.r = gymapi.Quat(
        #         start_rot[0], start_rot[1], start_rot[2], start_rot[3]
        #     )
        # else:
        #     start_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        if is_visual:
            num_envs = self.get_num_envs()
            col_group = num_envs + env_id
        else:
            col_group = env_id

        if enable_self_collisions:
            col_filter = 0
        else:
            col_filter = 1

        # env_ptr = self.get_env(env_id)
        # asset = self._load_asset(asset_file, fix_base)
        # actor_id = self._gym.create_actor(
        #     env_ptr, asset, start_pose, name, col_group, col_filter, segmentation_id
        # )

        # if self._enable_dof_force_sensors():
        #     self._gym.enable_actor_dof_force_sensors(env_ptr, actor_id)

        if disable_motors:
            control_mode = engine.ControlMode.none
        else:
            control_mode = self.get_control_mode()

        # dof_props = self._gym.get_actor_dof_properties(env_ptr, actor_id)
        robot = self.get_actor(0)
        kp = robot.data.joint_stiffness[env_id]
        kd = robot.data.joint_damping[env_id]
        # kp = dof_props["stiffness"]
        # kd = dof_props["damping"]

        torque_lim = robot.data.joint_effort_limits[env_id]
        # actuator_props = self._gym.get_actor_actuator_properties(env_ptr, actor_id)
        # motor_efforts = [prop.motor_effort for prop in actuator_props]
        # torque_lim = np.array(motor_efforts)

        if control_mode == engine.ControlMode.none:
            kp = torch.zeros_like(kp)
            kd = torch.zeros_like(kd)

        self._actor_kp[env_id].append(kp)
        self._actor_kd[env_id].append(kd)
        self._actor_torque_lim[env_id].append(torque_lim)

        # assert actor_id == len(self._actor_kp[env_id]) - 1
        # assert actor_id == len(self._actor_kd[env_id]) - 1
        # assert actor_id == len(self._actor_torque_lim[env_id]) - 1

        # drive_mode = self._control_mode_to_drive_mode(control_mode)
        # dof_props["driveMode"] = drive_mode
        # self._modify_control_mode_dof_props(control_mode, dof_props)

        # self._gym.set_actor_dof_properties(env_ptr, actor_id, dof_props)

        # if color is not None:
        #     num_bodies = self._gym.get_actor_rigid_body_count(env_ptr, actor_id)
        #     for b in range(num_bodies):
        #         self.set_rigid_body_color(env_id, actor_id, b, color)

        return env_id

    def _load_asset(self, file, fix_base):
        raise NotImplementedError()
        if file in self._asset_cache:
            asset = self._asset_cache[file]

        else:
            asset_options = gymapi.AssetOptions()
            asset_options.angular_damping = 0.01
            asset_options.max_angular_velocity = 100.0
            asset_options.fix_base_link = fix_base

            file_dir = os.path.dirname(file)
            file_name = os.path.basename(file)
            asset = self._gym.load_asset(self._sim, file_dir, file_name, asset_options)

            self._asset_cache[file] = asset

        return asset

    def get_actor_dof_limits(self, env_id, actor_id):  # type: ignore
        actor: Articulation = list(self.scene.articulations.keys())[actor_id]

        # TODO: Env does not discrimiate when there a remultiple actors w.r.t joint limits?
        # TODO: First index is always the envs, so when multiple robots, joint limits just get appended to vector?
        # joint_limits.shape = (N, 28, 2)
        dof_low = self.scene.articulations[actor].data.joint_limits[env_id][:, 0]
        dof_high = self.scene.articulations[actor].data.joint_limits[env_id][:, 1]
        return dof_low.detach().cpu().numpy(), dof_high.detach().cpu().numpy()

    def get_num_envs(self):
        return self._num_envs

    def get_env_spacing(self):
        return self._config["env_spacing"]

    def get_control_mode(self):  # type: ignore
        return self._control_mode

    def find_actor_body_id(self, env_id, actor_id, body_name):  # type: ignore
        actor = list(self.scene.articulations.keys())[0]
        robot = self.scene.articulations[actor]
        idx, name = robot.find_bodies(body_name)
        return idx[0]

    def get_actor(self, actor_id) -> Articulation:
        actor = list(self.scene.articulations.keys())[0]
        articulation = self.scene.articulations[actor]
        return articulation

    def get_root_pos(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.root_pos_w

    def get_root_rot(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return torch.cat(
            [robot.data.root_quat_w[..., 1:4], robot.data.root_quat_w[..., 0:1]], dim=-1
        )

    def get_root_vel(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.root_vel_w[..., :3]  # Only linear part

    def get_root_ang_vel(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.root_ang_vel_w

    def get_body_pos(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.body_pos_w

    def get_body_rot(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return torch.cat(
            [robot.data.body_quat_w[..., 1:4], robot.data.body_quat_w[..., 0:1]], dim=-1
        )

    def get_dof_pos(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.joint_pos

    def get_dof_vel(self, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.data.joint_vel

    def get_actor_dof_count(self, env_id, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return len(robot.joint_names)

    def calc_actor_mass(self, env_id, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        masses = robot.data.default_mass[env_id]
        total_mass = sum(masses)
        return total_mass

    def get_actor_body_names(self, env_id, actor_id):  # type: ignore
        robot = self.get_actor(actor_id)
        return robot.body_names

    def get_camera_pos(self):  # type: ignore
        # TODO: Access from simulation
        return [1.5, 0.0, 0.8]

    def get_contact_forces(self, actor_id):  # type: ignore
        # https://github.com/isaac-sim/IsaacLab/discussions/2833
        # TODO: Contact bodies can be found in .yaml config and deepmimicenv::L100
        # For now, return zero tensor
        # Will have to construct a tensor with the contact info in the indices where the bodies are that are specified in the config and the rest zero, because deepmimic_env::L903 uses the ids of the bodies to mask out the contact force matrix. So need to place our info accordingly
        robot = self.get_actor(actor_id)
        return torch.zeros(
            (robot.num_instances, 15, 3), device=self.scene.device
        )  # (N, num_bodies, dim), expects all bodies to export contact forces

    #

    def finalize_sim(self):
        # self._gym.prepare_sim(self._sim)
        self._build_sim_tensors()
        return

    def _build_sim_tensors(self):
        # root_state_tensor = self._gym.acquire_actor_root_state_tensor(self._sim)
        # dof_state_tensor = self._gym.acquire_dof_state_tensor(self._sim)
        # body_state_tensor = self._gym.acquire_rigid_body_state_tensor(self._sim)
        # contact_force_tensor = self._gym.acquire_net_contact_force_tensor(self._sim)

        # self._root_state_raw = gymtorch.wrap_tensor(root_state_tensor)
        # self._dof_state_raw = gymtorch.wrap_tensor(dof_state_tensor)
        # self._body_state_raw = gymtorch.wrap_tensor(body_state_tensor)
        # self._contact_force_raw = gymtorch.wrap_tensor(contact_force_tensor)

        # num_envs = self.get_num_envs()
        # num_actors = self._root_state_raw.shape[0]
        # self._actors_per_env = num_actors // num_envs

        # root_state = self._root_state_raw.view(
        #     [num_envs, self._actors_per_env, self._root_state_raw.shape[-1]]
        # )

        # self._root_state = root_state
        # self._root_pos = root_state[..., 0:3]
        # self._root_rot = root_state[..., 3:7]
        # self._root_vel = root_state[..., 7:10]
        # self._root_ang_vel = root_state[..., 10:13]

        # if self._dof_state_raw is not None:
        #     dofs_per_env = self._dof_state_raw.shape[0] // num_envs
        #     dof_state = self._dof_state_raw.view([num_envs, dofs_per_env, 2])
        #     self._dof_state = dof_state
        #     self._actor_dof_pos = []
        #     self._actor_dof_vel = []

        #     if self._enable_dof_force_sensors():
        #         dof_force_tensor = self._gym.acquire_dof_force_tensor(self._sim)
        #         self._dof_forces_raw = gymtorch.wrap_tensor(dof_force_tensor)
        #         dof_forces = self._dof_forces_raw.view([num_envs, dofs_per_env])
        #         self._actor_dof_forces = []

        #     dof_idx0 = 0
        #     for a in range(self._actors_per_env):
        #         actor_dof_dim = self.get_actor_dof_count(0, a)
        #         dof_idx1 = dof_idx0 + actor_dof_dim
        #         actor_dof_pos = dof_state[..., dof_idx0:dof_idx1, 0]
        #         actor_dof_vel = dof_state[..., dof_idx0:dof_idx1, 1]

        #         self._actor_dof_pos.append(actor_dof_pos)
        #         self._actor_dof_vel.append(actor_dof_vel)

        #         if self._enable_dof_force_sensors():
        #             actor_dof_force = dof_forces[..., dof_idx0:dof_idx1]
        #             self._actor_dof_forces.append(actor_dof_force)

        #         dof_idx0 = dof_idx1

        self._build_control_tensors()

    def _build_control_tensors(self):
        self._kp_raw = [torch.cat(kp) for kp in self._actor_kp]
        self._kp_raw = torch.stack(self._kp_raw, dim=0)

        self._kd_raw = [torch.cat(kd) for kd in self._actor_kd]
        self._kd_raw = torch.stack(self._kd_raw, dim=0)

        self._torque_lim_raw = [torch.cat(lim) for lim in self._actor_torque_lim]
        self._torque_lim_raw = torch.stack(self._torque_lim_raw, dim=0)

        self._dof_cmd_raw = torch.zeros_like(self._kp_raw)

        self._actor_dof_cmd = []
        self._actor_kp = []
        self._actor_kd = []
        self._actor_torque_lim = []

        dof_idx0 = 0
        actors_per_env = self.get_actors_per_env()
        for a in range(actors_per_env):
            actor_dof_dim = self.get_actor_dof_count(0, a)
            dof_idx1 = dof_idx0 + actor_dof_dim
            actor_dof_cmd = self._dof_cmd_raw[..., dof_idx0:dof_idx1]
            actor_kp = self._kp_raw[..., dof_idx0:dof_idx1]
            actor_kd = self._kd_raw[..., dof_idx0:dof_idx1]
            actor_torque_lim = self._torque_lim_raw[..., dof_idx0:dof_idx1]

            self._actor_dof_cmd.append(actor_dof_cmd)
            self._actor_kp.append(actor_kp)
            self._actor_kd.append(actor_kd)
            self._actor_torque_lim.append(actor_torque_lim)

            dof_idx0 = dof_idx1

    def _refresh_sim_tensors(self):
        return

    def get_actors_per_env(self):
        robot = self.get_actor(0)
        return int(robot.num_instances / self.scene.num_envs)

    def _get_dof_cmd_buf(self):
        return self._dof_cmd_raw
