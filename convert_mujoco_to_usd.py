import argparse
from isaaclab.app import AppLauncher


# add argparse arguments
parser = argparse.ArgumentParser(
    description="Demo on spawning different objects in multiple environments."
)
parser.add_argument(
    "--num_envs", type=int, default=1, help="Number of environments to spawn."
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# launch omniverse app
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import isaaclab.sim as sim_utils
from isaaclab.sim.converters import MjcfConverterCfg, MjcfConverter
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg


import isaacsim.extscache as cache


def main():
    """Main function."""
    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    # Set main camera
    sim.set_camera_view([2.5, 8.0, 6.0], [2.5, -5.0, 0.0])  # eye and target positions

    # Design scene
    converter_cfg = MjcfConverterCfg(
        asset_path="/isaac-sim/src/MimicKit/data/assets/humanoid/humanoid.xml",
        usd_dir="/isaac-sim/src/MimicKit/data/assets/humanoid/from_mjcf",
        usd_file_name="humanoid.usda",
        force_usd_conversion=True,
        fix_base=False,
    )
    # converter_cfg.joint_drive.gains.stiffness = None
    # converter_cfg.joint_drive.gains.damping = None

    converter = MjcfConverter(cfg=converter_cfg)

    # with Timer("[INFO] Time to randomize scene: "):
    #     # DO YOUR OWN OTHER KIND OF RANDOMIZATION HERE!
    #     # Note: Just need to acquire the right attribute about the property you want to set
    #     # Here is an example on setting color randomly
    #     randomize_shape_color(scene_cfg.object.prim_path)

    # Play the simulator

    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    # run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main execution
    main()
    # close sim app
    simulation_app.close()
