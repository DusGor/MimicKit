from util.logger import Logger

from .deepmimic_env import DeepMimicEnv

from util.common import create_name_reordering_fct


class DeepMimicEnvIsaacLab(DeepMimicEnv):
    def __init__(self, config, num_envs, device, visualize):
        super().__init__(config, num_envs, device, visualize)

    def _build_envs(self, config, num_envs):
        self._ref_char_ids = []
        self._char_ids = []

        env_config = config["env"]
        char_file = env_config["char_file"]
        self._build_kin_char_model(char_file)

        init_pose = env_config.get("init_pose", None)
        # self._parse_init_pose(init_pose, self._device)

        # TODO: num_envs will be passed to the cfg. From here we will mostly follow
        # TODO: the tempalte from the IsaacLab documentation

        # TODO: or we keep the old loop and create our scene like this?
        # ! Definitely look more into how this is done in IsaacLab!!!

        #  def _setup_scene(self):
        # self.cartpole = Articulation(self.cfg.robot_cfg)
        # # add ground plane
        # spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg()
        # # clone, filter, and replicate
        # self.scene.clone_environments(copy_from_source=False)
        # self.scene.filter_collisions(global_prim_paths=[])
        # # add articulation to scene
        # self.scene.articulations["cartpole"] = self.cartpole
        # # add lights
        # light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
        # light_cfg.func("/World/Light", light_cfg)

        # for e in range(num_envs):
        #     Logger.print("Building {:d}/{:d} envs".format(e + 1, num_envs), end='\r')
        #     env_id = self._engine.create_env()
        #     assert(env_id == e)
        #     self._build_env(env_id, config)

        # Logger.print("\n")

        Logger.print("Building {:d} envs".format(num_envs), end="\r")  # type: ignore
        env_id = self._engine.create_env()

        for id in range(env_id):
            self._build_env(id, config)

        Logger.print("\n")

        motion_file = config["env"]["motion_file"]
        self._load_motions(motion_file)
        return

    def _build_env(self, env_id, config):
        char_col = self._get_char_color()
        char_id = self._build_character(env_id, config, color=char_col)
        self._char_ids.append(env_id)
        # TODO: Char_id cannot be env id, because it refrs to the individual robots in a single env instance??

        self._char_ids.append(char_id)
        char_id0 = self._char_ids[0]
        # assert char_id0 == char_id

        if self._enable_ref_char():
            ref_char_col = self._get_ref_char_color()
            ref_char_id = self._build_ref_character(env_id, config, color=ref_char_col)
            self._ref_char_ids.append(ref_char_id)

            self._ref_char_ids.append(ref_char_id)

            ref_char_id0 = self._ref_char_ids[0]
            # assert ref_char_id0 == ref_char_id

        return

    def _validate_envs(self):
        # checks to make sure the kinematic model is consistent with the simulation model
        char_id = self._get_char_id()
        sim_body_names = self._engine.get_actor_body_names(0, char_id)
        kin_body_names = self._kin_char_model.get_body_names()

        self.isaaclab_2_mimickit_body_names_reordering_fct = create_name_reordering_fct(
            source_name_order=sim_body_names, target_name_order=kin_body_names
        )
        self.mimickit_2_isaaclab_body_names_reordering_fct = create_name_reordering_fct(
            source_name_order=kin_body_names, target_name_order=sim_body_names
        )

        sim_body_names = self.isaaclab_2_mimickit_body_names_reordering_fct(
            sim_body_names
        )

        for sim_name, kin_name in zip(sim_body_names, kin_body_names):
            assert sim_name == kin_name
        return

    def _reset_envs(self, env_ids):
        robot = self._engine.get_actor(0)
        joint_pos = robot.data.default_joint_pos.clone()[env_ids]
        joint_vel = robot.data.default_joint_vel.clone()[env_ids]
        root_state = robot.data.root_state_w.clone()[env_ids]

        robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        robot.reset(env_ids=env_ids)

        if len(env_ids) > 0:
            self._reset_char(env_ids)
        return

    # def _build_env(self, env_id, config):
    #     raise NotImplementedError()
    #     # TODO: Check if have to change this. This was originally intended to work with
    #     # TODO: individual environments as individual instances. However,
    #     # TODO: in IsaacLab multiple environments usually come as one package
    #     super()._build_env(env_id, config)

    #     if self._enable_ref_char():
    #         ref_char_col = self._get_ref_char_color()
    #         ref_char_id = self._build_ref_character(env_id, config, color=ref_char_col)
    #         self._ref_char_ids.append(ref_char_id)

    #         if env_id == 0:
    #             self._ref_char_ids.append(ref_char_id)
    #         else:
    #             ref_char_id0 = self._ref_char_ids[0]
    #             assert ref_char_id0 == ref_char_id

    #     return
