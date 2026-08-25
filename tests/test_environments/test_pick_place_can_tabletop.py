import itertools

import numpy as np

import robosuite as suite


ENV_NAMES = (
    "PickPlaceCanTabletop",
    "PickPlaceCanTabletopMilk",
    "PickPlaceCanTabletopRaisedMilk",
    "PickPlaceCanTabletopCereal",
)


def make_env(name, seed=7):
    return suite.make(
        name,
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        initialization_noise=None,
        seed=seed,
    )


def test_tabletop_environments_are_registered_and_resettable():
    for name in ENV_NAMES:
        assert name in suite.ALL_ENVIRONMENTS
        env = make_env(name)
        obs = env.reset()
        assert env.robots[0].gripper["right"].__class__.__name__ == "RethinkGripper"
        assert obs["Can_pos"].shape == (3,)
        assert obs["GoalTray_pos"].shape == (3,)
        assert env.can.joints
        assert not env.goal_tray.joints
        if env.has_obstacle:
            assert not env.obstacle.joints
            assert obs["Obstacle_pos"].shape == (3,)
            expected = ["Can", env.obstacle.name]
            if name == "PickPlaceCanTabletopRaisedMilk":
                expected.append("MilkSupport")
                assert env.obstacle_support is not None
            else:
                assert env.obstacle_support is None
            assert [obj.name for obj in env.objects] == expected
        else:
            assert [obj.name for obj in env.objects] == ["Can"]
        assert "GoalTray" not in [obj.name for obj in env.objects]
        env.close()


def test_reset_distribution_and_obstacle_corridor_contract():
    for name in ENV_NAMES:
        env = make_env(name, seed=11)
        env.reset()
        start_xy = env.sim.data.body_xpos[env.can_body_id, :2]
        goal_xy = env.goal_xy
        assert np.all(np.abs(start_xy - env.start_center) <= env.start_half_range + 1e-8)
        assert np.all(np.abs(goal_xy - env.goal_center) <= env.goal_half_range + 1e-8)

        if env.has_obstacle:
            path = goal_xy - start_xy
            tangent = path / np.linalg.norm(path)
            normal = np.array([-tangent[1], tangent[0]])
            relative = env.obstacle_xy - start_xy
            fraction = float(relative @ tangent / np.linalg.norm(path))
            lateral = abs(float(relative @ normal))
            assert env.obstacle_path_fraction_range[0] <= fraction <= env.obstacle_path_fraction_range[1]
            assert env.obstacle_lateral_offset_range[0] <= lateral <= env.obstacle_lateral_offset_range[1]
            assert lateral > 0.0
        env.close()


def test_pickplacecan_style_success_requires_goal_and_retreat():
    env = make_env("PickPlaceCanTabletop", seed=13)
    env.reset()

    placed_qpos = np.array(
        [
            env.goal_xy[0],
            env.goal_xy[1],
            env.table_offset[2] - env.can.bottom_offset[-1],
            1.0,
            0.0,
            0.0,
            0.0,
        ]
    )
    env.sim.data.set_joint_qpos(env.can.joints[0], placed_qpos)
    env.sim.forward()
    assert env._can_in_goal()
    assert env._check_success()

    outside_qpos = placed_qpos.copy()
    outside_qpos[0] = env.goal_xy[0] + env.goal_tray_inner_size[0]
    env.sim.data.set_joint_qpos(env.can.joints[0], outside_qpos)
    env.sim.forward()
    assert not env._can_in_goal()
    assert not env._check_success()
    env.close()


def test_cereal_wide_axis_is_transverse_to_transport_path():
    env = make_env("PickPlaceCanTabletopCereal", seed=17)
    env.reset()
    start_xy = env.sim.data.body_xpos[env.can_body_id, :2]
    tangent = env.goal_xy - start_xy
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])

    yaw = env.obstacle_yaw
    cereal_local_y_world = np.array([-np.sin(yaw), np.cos(yaw)])
    assert abs(float(cereal_local_y_world @ normal)) > 1.0 - 1e-8
    env.close()


def test_static_obstacle_collision_geometry_rests_on_table():
    for name in (
        "PickPlaceCanTabletopMilk",
        "PickPlaceCanTabletopRaisedMilk",
        "PickPlaceCanTabletopCereal",
    ):
        env = make_env(name, seed=23)
        env.reset()
        minimum_z = np.inf
        for geom_name in env.obstacle.contact_geoms:
            geom_id = env.sim.model.geom_name2id(geom_name)
            center = env.sim.model.geom_aabb[geom_id, :3]
            half_size = env.sim.model.geom_aabb[geom_id, 3:]
            corners = np.array(
                [center + half_size * np.asarray(signs) for signs in itertools.product((-1.0, 1.0), repeat=3)]
            )
            rotation = env.sim.data.geom_xmat[geom_id].reshape(3, 3)
            world_corners = env.sim.data.geom_xpos[geom_id] + corners @ rotation.T
            minimum_z = min(minimum_z, float(world_corners[:, 2].min()))
        expected_minimum_z = env.table_offset[2] + env.obstacle_support_height
        assert np.isclose(minimum_z, expected_minimum_z, atol=1e-8)
        if env.obstacle_support is not None:
            support_minimum_z = np.inf
            for geom_name in env.obstacle_support.contact_geoms:
                geom_id = env.sim.model.geom_name2id(geom_name)
                center = env.sim.model.geom_aabb[geom_id, :3]
                half_size = env.sim.model.geom_aabb[geom_id, 3:]
                support_minimum_z = min(
                    support_minimum_z,
                    float(env.sim.data.geom_xpos[geom_id, 2] + center[2] - half_size[2]),
                )
            assert np.isclose(support_minimum_z, env.table_offset[2], atol=1e-8)
        env.close()
