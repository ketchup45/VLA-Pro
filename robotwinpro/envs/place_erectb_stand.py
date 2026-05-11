from ._base_task import Base_Task
from .utils import *
import sapien
import math
import glob
from copy import deepcopy


class place_erectb_stand(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.28, 0.28],
            ylim=[-0.05, 0.05],
            qpos=[0.66, 0.66, -0.25, -0.25],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 3, 0],
        )
        while abs(rand_pos.p[0]) < 0.2:
            rand_pos = rand_pose(
                xlim=[-0.28, 0.28],
                ylim=[-0.05, 0.05],
                qpos=[0.66, 0.66, -0.25, -0.25],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 3, 0],
            )

        self.modelid = 8
        self.modelname = "001_bottle"

        self.bottle = create_actor(
            scene=self,
            pose=rand_pos,
            modelname=self.modelname,
            convex=True,
            model_id=self.modelid,
        )
        self.bottle.set_mass(0.05)

        bottle_pos = self.bottle.get_pose()
        if bottle_pos.p[0] > 0:
            xlim = [0.0, 0.05]
        else:
            xlim = [-0.05, 0.0]
        target_rand_pos = rand_pose(
            xlim=xlim,
            ylim=[-0.15, -0.1],
            qpos=[0.707, 0.707, 0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 6, 0],
        )
        while ((bottle_pos.p[0] - target_rand_pos.p[0])**2 + (bottle_pos.p[1] - target_rand_pos.p[1])**2) < 0.01:
            target_rand_pos = rand_pose(
                xlim=xlim,
                ylim=[-0.15, -0.1],
                qpos=[0.707, 0.707, 0.0, 0.0],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 6, 0],
            )
        id_list = [2]
        self.displaystand_id = np.random.choice(id_list)
        self.displaystand = create_actor(
            scene=self,
            pose=target_rand_pos,
            modelname="074_displaystand",
            convex=True,
            model_id=self.displaystand_id,
        )

        self.bottle.set_mass(0.01)
        self.displaystand.set_mass(0.01)

        self.add_prohibit_area(self.displaystand, padding=0.05)
        self.add_prohibit_area(self.bottle, padding=0.1)

    def play_once(self):
        # Determine which arm to use based on bottle's x position
        arm_tag = ArmTag("right" if self.bottle.get_pose().p[0] > 0 else "left")

        # Grasp the bottle with specified arm
        self.move(self.grasp_actor(self.bottle, arm_tag=arm_tag, pre_grasp_dis=0.08))
        # Lift the bottle up by 0.06 meters in z-direction
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.08))

        # Get the target pose from display stand's functional point
        displaystand_pose = self.displaystand.get_functional_point(0)

        # Place the bottle onto the display stand with free constraint
        self.move(
            self.place_actor(
                self.bottle,
                arm_tag=arm_tag,
                target_pose=displaystand_pose,
                constrain="free",
                pre_dis=0.07,
            ))

        # Store information about the bottles and arm used in the info dictionary
        self.info["info"] = {
            "{A}": f"{self.modelname}/base{self.modelid}",
            "{B}": f"074_displaystand/base{self.displaystand_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        bottle_pose = self.bottle.get_pose().p
        displaystand_pose = self.displaystand.get_pose().p
        eps1 = 0.07

        mat = self.bottle.get_pose().to_transformation_matrix()
        bottle_height_axis = mat[:3, 1]
        is_upright = bottle_height_axis[2] > 0.85
        # print("bottle_height_axis:", bottle_height_axis)

        return (np.all(abs(bottle_pose[:2] - displaystand_pose[:2]) < np.array([eps1, eps1]))
                and (self.robot.is_left_gripper_open() and self.robot.is_right_gripper_open())
                and is_upright and bottle_pose[2] > displaystand_pose[2]
        )
