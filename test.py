"""Launch Isaac Sim Simulator first."""

import argparse
import os
from pathlib import Path
from typing import Generator

from isaaclab.app import AppLauncher

from jaxtyping import Float32
from typeguard import typechecked
import yaml

import pinocchio as pin  # ! Keep, must be loaded before App is launched


# add argparse arguments
parser = argparse.ArgumentParser(
    description="Demo on spawning different objects in multiple environments.",
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=2,
    help="Number of environments to spawn.",
)
parser.add_argument(
    "--env_spacing",
    type=float,
    default=2.0,
    help="Space between individual environments.",
)


# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


"""Rest everything follows."""

import torch

import isaaclab.sim as sim_utils  # type: ignore
from isaaclab.assets import AssetBaseCfg, ArticulationCfg  # type: ignore
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # type: ignore
from isaaclab.sim import SimulationContext  # type: ignore
from isaaclab.utils.timer import Timer  # type: ignore
from isaaclab.utils import configclass  # type: ignore
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import (  # type: ignore
    AssetBaseCfg,
    Articulation,
    RigidObjectCfg,
    RigidObjectCollectionCfg,
    RigidObjectCollection,
)


@configclass
class MySceneCfg(InteractiveSceneCfg):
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
                disable_gravity=True,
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
            pos=(0.0, 0.0, 0.9),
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


##
# Simulation Loop
##
def run_simulator(sim: SimulationContext, scene: InteractiveScene):
    """Runs the simulation loop."""
    # * Extract scene entities
    robot = scene.articulations["robot"]
    # Define simulation stepping
    sim_dt = sim.get_physics_dt()

    count = 0
    index = 0
    # Simulation loop
    while simulation_app.is_running():
        # reset every 500 steps
        if count % 500 == 0:
            pass
            # right_joint_pos = robot_right.data.default_joint_pos.clone()
            # right_joint_vel = robot_right.data.default_joint_vel.clone()
            # robot_right.write_joint_state_to_sim(right_joint_pos, right_joint_vel)
            # robot_right.reset()

            # left_joint_pos = robot_left.data.default_joint_pos.clone()
            # left_joint_vel = robot_left.data.default_joint_vel.clone()
            # robot_left.write_joint_state_to_sim(left_joint_pos, left_joint_vel)
            # robot_left.reset()

            # # right_hand_controller.reset()
            # # left_hand_controller.reset()

            # robot_right.update(sim_dt)
            # index = vis_index

        else:
            # DO STUFF
            cmd = torch.randn((1, 28))
            robot.set_joint_position_target(cmd)

        scene.write_data_to_sim()

        # perform step
        sim.step(render=True)
        # update buffers
        scene.update(sim_dt)
        # update sim-time
        count += 1


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view((1.5, 0.0, 0.8), (0.3, 0.0, 0.0))  # eye and target positions

    # Design scene
    scene_cfg = MySceneCfg(
        num_envs=args_cli.num_envs,
        env_spacing=args_cli.env_spacing,
        replicate_physics=False,
    )
    with Timer("[INFO] Time to create scene: "):
        scene = InteractiveScene(scene_cfg)

    # Play the simulator
    with Timer("[INFO] Time to reset the sim: "):
        sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main execution
    main()
    # close sim app
    simulation_app.close()
