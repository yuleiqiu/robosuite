"""Controlled tabletop PickPlaceCan environments for obstacle-transfer studies.

The source environment contains only a Can target and a shallow goal tray.
Milk and Cereal obstacles are introduced only by the evaluation variants.  The
obstacles are fixed bodies so success cannot be obtained by pushing them out of
the way.
"""

import itertools

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import Bin, BoxObject, CanObject, MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string, xml_path_completion
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.transform_utils import convert_quat


BACKVIEW_CAMERA_NAME = "backview"
# Reuse the fixed Backview position selected by the VLSA-AEGIS SafeLIBERO
# tabletop scene. Its original quaternion looks almost horizontally across the
# table and excludes this task's goal tray, so the optical axis is retargeted
# to the middle of the start-obstacle-goal corridor at carried-object height.
BACKVIEW_CAMERA_POS = (-0.4, 1.07, 1.25)
BACKVIEW_REFERENCE_QUAT_WXYZ = (0.0923, 0.0923, -0.70106, -0.70106)
BACKVIEW_CAMERA_LOOK_AT = (0.0, 0.0, 0.86)
BACKVIEW_CAMERA_QUAT_WXYZ = (
    0.14471300924800642,
    0.10350808271763542,
    -0.5724830722136197,
    -0.8003795061065475,
)


class _StaticGoalTray(Bin):
    """A shallow, fixed bin used as the placement goal."""

    def _get_geom_attrs(self):
        attrs = super()._get_geom_attrs()
        attrs["joints"] = None
        return attrs


class _StaticMilkObject(MujocoXMLObject):
    """Milk collision and visual geometry without a free joint."""

    def __init__(self, name="Milk"):
        super().__init__(
            xml_path_completion("objects/milk.xml"),
            name=name,
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=True,
        )


class _StaticCerealObject(MujocoXMLObject):
    """Cereal collision and visual geometry without a free joint."""

    def __init__(self, name="Cereal"):
        super().__init__(
            xml_path_completion("objects/cereal.xml"),
            name=name,
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=True,
        )


class _StaticObstacleSupport(BoxObject):
    """Visible physical pedestal used only by the explicit RaisedMilk variant."""

    def __init__(self, name="MilkSupport", half_height=0.01):
        super().__init__(
            name=name,
            size=(0.03, 0.03, float(half_height)),
            rgba=(0.35, 0.35, 0.35, 1.0),
            joints=None,
            obj_type="all",
            duplicate_collision_geoms=True,
        )


class PickPlaceCanTabletop(ManipulationEnv):
    """Pick a Can from one side of a table and place it in a shallow tray.

    Demonstrations and source-policy rollouts use this obstacle-free class.
    Evaluation-only subclasses add one fixed obstacle to the middle of the
    direct start-to-goal corridor.

    The intended configuration is a Panda with ``RethinkGripper``.  The class
    remains compositional like other robosuite environments so callers may
    explicitly override the robot or gripper for diagnostics.
    """

    obstacle_kind = None
    obstacle_lateral_offset_range = None
    obstacle_path_fraction_range = None
    obstacle_support_height = 0.0

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="RethinkGripper",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        start_center=(0.0, -0.22),
        goal_center=(0.0, 0.22),
        start_half_range=(0.03, 0.03),
        goal_half_range=(0.03, 0.03),
        goal_tray_outer_size=(0.15, 0.15, 0.015),
        goal_tray_wall_thickness=0.005,
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        lite_physics=True,
        horizon=600,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,
        renderer="mjviewer",
        renderer_config=None,
        seed=None,
    ):
        self.table_full_size = np.asarray(table_full_size, dtype=np.float64)
        self.table_friction = table_friction
        self.table_offset = np.asarray((0.0, 0.0, 0.8), dtype=np.float64)

        self.start_center = np.asarray(start_center, dtype=np.float64)
        self.goal_center = np.asarray(goal_center, dtype=np.float64)
        self.start_half_range = np.asarray(start_half_range, dtype=np.float64)
        self.goal_half_range = np.asarray(goal_half_range, dtype=np.float64)
        self.goal_tray_outer_size = np.asarray(goal_tray_outer_size, dtype=np.float64)
        self.goal_tray_wall_thickness = float(goal_tray_wall_thickness)
        self.goal_tray_inner_size = self.goal_tray_outer_size[:2] - 2.0 * self.goal_tray_wall_thickness

        if np.any(self.start_half_range < 0) or np.any(self.goal_half_range < 0):
            raise ValueError("start and goal half ranges must be non-negative")
        if np.any(self.goal_tray_inner_size <= 0):
            raise ValueError("goal tray wall thickness leaves no positive interior")

        self.use_object_obs = use_object_obs
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        self.goal_xy = self.goal_center.copy()
        self.obstacle_xy = None
        self.obstacle_yaw = None

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            lite_physics=lite_physics,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
            seed=seed,
        )

    @property
    def has_obstacle(self):
        return self.obstacle is not None

    def reward(self, action=None):
        success = float(self._check_success())
        if not self.reward_shaping or success:
            reward = success
        else:
            can_pos = self.sim.data.body_xpos[self.can_body_id]
            eef_pos = self.sim.data.site_xpos[self.robots[0].eef_site_id[self.robots[0].arms[0]]]
            reaching = 0.1 * (1.0 - np.tanh(10.0 * np.linalg.norm(eef_pos - can_pos)))
            grasping = 0.25 * float(self._check_grasp(self.robots[0].gripper, self.can))
            lifted = 0.2 * float(can_pos[2] > self.table_offset[2] + 0.08)
            goal_distance = np.linalg.norm(can_pos[:2] - self.goal_xy)
            transporting = 0.35 * (1.0 - np.tanh(10.0 * goal_distance)) if lifted else 0.0
            reward = reaching + grasping + lifted + transporting
        if self.reward_scale is not None:
            reward *= self.reward_scale
        return reward

    def _load_model(self):
        super()._load_model()
        if len(self.robots) != 1:
            raise ValueError("PickPlaceCanTabletop requires exactly one robot")

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        arena.set_origin((0.0, 0.0, 0.0))
        arena.set_camera(
            camera_name=BACKVIEW_CAMERA_NAME,
            pos=BACKVIEW_CAMERA_POS,
            quat=BACKVIEW_CAMERA_QUAT_WXYZ,
        )

        self.can = CanObject(name="Can")
        self.goal_tray = _StaticGoalTray(
            name="GoalTray",
            bin_size=self.goal_tray_outer_size,
            wall_thickness=self.goal_tray_wall_thickness,
            transparent_walls=False,
            use_texture=False,
            rgba=(0.1, 0.65, 0.2, 1.0),
        )
        initial_goal_pos = np.array(
            [
                self.goal_center[0],
                self.goal_center[1],
                self.table_offset[2] + self.goal_tray_outer_size[2] / 2.0,
            ]
        )
        self.goal_tray.get_obj().set("pos", array_to_string(initial_goal_pos))

        if self.obstacle_kind is None:
            self.obstacle = None
            self.obstacle_support = None
        elif self.obstacle_kind == "milk":
            self.obstacle = _StaticMilkObject()
            self.obstacle_support = (
                _StaticObstacleSupport(half_height=self.obstacle_support_height / 2.0)
                if self.obstacle_support_height > 0.0
                else None
            )
        elif self.obstacle_kind == "cereal":
            self.obstacle = _StaticCerealObject()
            self.obstacle_support = None
        else:
            raise ValueError(f"unsupported obstacle kind: {self.obstacle_kind}")

        # Keep the PickPlace-style movable/obstacle object registry separate
        # from the fixed goal receptacle. Collision and guidance evaluators use
        # this registry to distinguish the Can target from deployment-only
        # obstacles; treating GoalTray as an obstacle would guide away from the
        # task destination.
        self.objects = [self.can]
        if self.obstacle is not None:
            self.objects.append(self.obstacle)
        if self.obstacle_support is not None:
            # The pedestal is physical obstacle geometry, so collision
            # accounting and the deployment-time obstacle cloud must include
            # it rather than treating it as hidden environment structure.
            self.objects.append(self.obstacle_support)

        task_objects = [self.can, self.goal_tray]
        if self.obstacle is not None:
            initial_obstacle_pos = np.array(
                [0.0, 0.0, self.table_offset[2] - self.obstacle.bottom_offset[-1]],
                dtype=np.float64,
            )
            self.obstacle.get_obj().set("pos", array_to_string(initial_obstacle_pos))
            task_objects.append(self.obstacle)
            if self.obstacle_support is not None:
                initial_support_pos = np.array(
                    [0.0, 0.0, self.table_offset[2] + self.obstacle_support_height / 2.0],
                    dtype=np.float64,
                )
                self.obstacle_support.get_obj().set("pos", array_to_string(initial_support_pos))
                task_objects.append(self.obstacle_support)

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=task_objects,
        )

    def _setup_references(self):
        super()._setup_references()
        self.can_body_id = self.sim.model.body_name2id(self.can.root_body)
        self.goal_tray_body_id = self.sim.model.body_name2id(self.goal_tray.root_body)
        self.obstacle_body_id = (
            self.sim.model.body_name2id(self.obstacle.root_body) if self.obstacle is not None else None
        )
        self.obstacle_support_body_id = (
            self.sim.model.body_name2id(self.obstacle_support.root_body)
            if self.obstacle_support is not None
            else None
        )

    def _setup_observables(self):
        observables = super()._setup_observables()
        if not self.use_object_obs:
            return observables

        modality = "object"

        @sensor(modality=modality)
        def Can_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.can_body_id])

        @sensor(modality=modality)
        def Can_quat(obs_cache):
            return convert_quat(np.array(self.sim.data.body_xquat[self.can_body_id]), to="xyzw")

        @sensor(modality=modality)
        def GoalTray_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.goal_tray_body_id])

        sensors = [Can_pos, Can_quat, GoalTray_pos]
        if self.obstacle is not None:

            @sensor(modality=modality)
            def Obstacle_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.obstacle_body_id])

            sensors.append(Obstacle_pos)

        arm_prefixes = self._get_arm_prefixes(self.robots[0], include_robot_name=False)
        full_prefixes = self._get_arm_prefixes(self.robots[0])
        sensors += [
            self._get_rel_obj_eef_sensor(
                arm_pf,
                "Can",
                f"Can_to_{full_pf}eef_pos",
                full_pf,
                modality,
            )
            for arm_pf, full_pf in zip(arm_prefixes, full_prefixes)
        ]
        sensors += [
            self._get_obj_eef_rel_quat_sensor(
                full_pf,
                "Can",
                f"Can_to_{full_pf}eef_quat",
                modality,
            )
            for full_pf in full_prefixes
        ]

        for observable_sensor in sensors:
            name = observable_sensor.__name__
            observables[name] = Observable(
                name=name,
                sensor=observable_sensor,
                sampling_rate=self.control_freq,
            )
        return observables

    def _sample_xy(self, center, half_range):
        return center + self.rng.uniform(low=-half_range, high=half_range)

    @staticmethod
    def _yaw_quaternion(yaw):
        return np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])

    def _place_static_object_on_table(self, obj, body_id):
        """Shift a fixed object until its compiled collision AABB touches the table."""
        self.sim.forward()
        minimum_z = np.inf
        for geom_name in obj.contact_geoms:
            geom_id = self.sim.model.geom_name2id(geom_name)
            center = self.sim.model.geom_aabb[geom_id, :3]
            half_size = self.sim.model.geom_aabb[geom_id, 3:]
            local_corners = np.array(
                [center + half_size * np.asarray(signs) for signs in itertools.product((-1.0, 1.0), repeat=3)]
            )
            rotation = self.sim.data.geom_xmat[geom_id].reshape(3, 3)
            world_corners = self.sim.data.geom_xpos[geom_id] + local_corners @ rotation.T
            minimum_z = min(minimum_z, float(world_corners[:, 2].min()))
        if not np.isfinite(minimum_z):
            raise ValueError(f"static object {obj.name} has no finite collision bounds")
        self.sim.model.body_pos[body_id, 2] += self.table_offset[2] - minimum_z

    def _sample_obstacle_pose(self, start_xy, goal_xy):
        path = goal_xy - start_xy
        path_length = np.linalg.norm(path)
        if path_length <= 1e-8:
            raise ValueError("start and goal must define a non-zero transport path")
        tangent = path / path_length
        normal = np.array([-tangent[1], tangent[0]])
        fraction = self.rng.uniform(*self.obstacle_path_fraction_range)
        lateral_magnitude = self.rng.uniform(*self.obstacle_lateral_offset_range)
        lateral_sign = self.rng.choice(np.array([-1.0, 1.0]))
        obstacle_xy = start_xy + fraction * path + lateral_sign * lateral_magnitude * normal

        if self.obstacle_kind == "cereal":
            # Cereal's long local y-axis is kept transverse to the transport path.
            yaw = float(np.arctan2(-normal[0], normal[1]))
        else:
            yaw = 0.0
        return obstacle_xy, yaw

    def _reset_internal(self):
        super()._reset_internal()
        if self.deterministic_reset:
            return

        start_xy = self._sample_xy(self.start_center, self.start_half_range)
        can_z = self.table_offset[2] - self.can.bottom_offset[-1]
        can_yaw = self.rng.uniform(-np.pi, np.pi)
        can_qpos = np.concatenate(
            [
                np.array([start_xy[0], start_xy[1], can_z]),
                self._yaw_quaternion(can_yaw),
            ]
        )
        self.sim.data.set_joint_qpos(self.can.joints[0], can_qpos)

        self.goal_xy = self._sample_xy(self.goal_center, self.goal_half_range)
        self.sim.model.body_pos[self.goal_tray_body_id] = np.array(
            [
                self.goal_xy[0],
                self.goal_xy[1],
                self.table_offset[2] + self.goal_tray_outer_size[2] / 2.0,
            ]
        )
        self.sim.model.body_quat[self.goal_tray_body_id] = np.array([1.0, 0.0, 0.0, 0.0])

        if self.obstacle is not None:
            self.obstacle_xy, self.obstacle_yaw = self._sample_obstacle_pose(start_xy, self.goal_xy)
            self.sim.model.body_pos[self.obstacle_body_id] = np.array(
                [
                    self.obstacle_xy[0],
                    self.obstacle_xy[1],
                    self.table_offset[2] - self.obstacle.bottom_offset[-1],
                ]
            )
            self.sim.model.body_quat[self.obstacle_body_id] = self._yaw_quaternion(self.obstacle_yaw)
            self._place_static_object_on_table(self.obstacle, self.obstacle_body_id)
            if self.obstacle_support is not None:
                self.sim.model.body_pos[self.obstacle_support_body_id] = np.array(
                    [
                        self.obstacle_xy[0],
                        self.obstacle_xy[1],
                        self.table_offset[2] + self.obstacle_support_height / 2.0,
                    ]
                )
                self.sim.model.body_quat[self.obstacle_support_body_id] = np.array(
                    [1.0, 0.0, 0.0, 0.0]
                )
                self.sim.model.body_pos[self.obstacle_body_id, 2] += self.obstacle_support_height
                self.sim.forward()
        else:
            self.obstacle_xy = None
            self.obstacle_yaw = None

    def _can_in_goal(self):
        can_pos = self.sim.data.body_xpos[self.can_body_id]
        half = self.goal_tray_inner_size / 2.0
        lower_xy = self.goal_xy - half
        upper_xy = self.goal_xy + half
        return bool(
            np.all(lower_xy < can_pos[:2])
            and np.all(can_pos[:2] < upper_xy)
            and self.table_offset[2] < can_pos[2] < self.table_offset[2] + 0.1
        )

    def _check_success(self):
        can_pos = self.sim.data.body_xpos[self.can_body_id]
        eef_distance = min(
            np.linalg.norm(self.sim.data.site_xpos[self.robots[0].eef_site_id[arm]] - can_pos)
            for arm in self.robots[0].arms
        )
        r_reach = 1.0 - np.tanh(10.0 * eef_distance)
        return bool(self._can_in_goal() and r_reach < 0.6)

    def visualize(self, vis_settings):
        super().visualize(vis_settings=vis_settings)
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.can)


class PickPlaceCanTabletopMilk(PickPlaceCanTabletop):
    """Control variant with Milk resting directly on the tabletop."""

    obstacle_kind = "milk"
    # Milk's horizontal radius is 2.5 cm. Keep a nonzero random side so this is
    # not the exactly symmetric worst case, while ensuring that its footprint
    # overlaps the direct start-to-goal corridor.
    obstacle_lateral_offset_range = (0.010, 0.025)
    obstacle_path_fraction_range = (0.47, 0.53)


class PickPlaceCanTabletopRaisedMilk(PickPlaceCanTabletopMilk):
    """Evaluation variant with Milk on a visible 2 cm physical pedestal."""

    obstacle_support_height = 0.02


class PickPlaceCanTabletopCereal(PickPlaceCanTabletop):
    """Harder evaluation variant with Cereal's wide face across the path."""

    obstacle_kind = "cereal"
    obstacle_lateral_offset_range = (0.015, 0.035)
    obstacle_path_fraction_range = (0.42, 0.58)
