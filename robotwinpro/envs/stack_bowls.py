from ._base_task import Base_Task
from .utils import *
import sapien
import math
import glob
from copy import deepcopy


class stack_bowls(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.28, 0.28],
            ylim=[-0.05, 0.05],
            qpos=[0.707, 0.707, 0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 3, 0],
        )
        while abs(rand_pos.p[0]) < 0.2:
            rand_pos = rand_pose(
                xlim=[-0.28, 0.28],
                ylim=[-0.05, 0.05],
                qpos=[0.707, 0.707, 0.0, 0.0],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 3, 0],
            )

        def get_available_model_ids(modelname):
            asset_path = os.path.join("assets/objects", modelname)
            json_files = glob.glob(os.path.join(asset_path, "model_data*.json"))

            available_ids = []
            for file in json_files:
                base = os.path.basename(file)
                try:
                    idx = int(base.replace("model_data", "").replace(".json", ""))
                    available_ids.append(idx)
                except ValueError:
                    continue

            return available_ids

        object_list = [
            "002_bowl",
        ]
        self.selected_modelname = np.random.choice(object_list)
        available_model_ids = [3]
        if not available_model_ids:
            raise ValueError(f"No available model_data.json files found for {self.selected_modelname}")
        self.selected_model_id = np.random.choice(available_model_ids)
        self.object = create_actor(
            scene=self,
            pose=rand_pos,
            modelname=self.selected_modelname,
            convex=True,
            model_id=self.selected_model_id,
        )
        self.object.set_mass(0.05)

        object_pos = self.object.get_pose()
        if object_pos.p[0] > 0:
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
        while ((object_pos.p[0] - target_rand_pos.p[0])**2 + (object_pos.p[1] - target_rand_pos.p[1])**2) < 0.01:
            target_rand_pos = rand_pose(
                xlim=xlim,
                ylim=[-0.15, -0.1],
                qpos=[0.707, 0.707, 0.0, 0.0],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 6, 0],
            )
        id_list = [3]
        self.middle_bowl_id = np.random.choice(id_list)
        self.middle_bowl = create_actor(
            scene=self,
            pose=target_rand_pos,
            modelname="002_bowl",
            convex=True,
            model_id=self.middle_bowl_id,
        )

        self.quat_of_target_pose = [0, 0.707, 0.707, 0]
        self.object.set_mass(0.01)
        self.middle_bowl.set_mass(0.01)

        self.add_prohibit_area(self.middle_bowl, padding=0.05)
        self.add_prohibit_area(self.object, padding=0.1)

    def move_bowl(self, actor, target_pose):
        actor_pose = actor.get_pose().p
        arm_tag = ArmTag("left" if actor_pose[0] < 0 else "right")

        if self.las_arm is None or arm_tag == self.las_arm:
            self.move(
                self.grasp_actor(
                    actor,
                    arm_tag=arm_tag,
                    contact_point_id=[0, 2][int(arm_tag == "left")],
                    pre_grasp_dis=0.1,
                ))
        else:
            self.move(
                self.grasp_actor(
                    actor,
                    arm_tag=arm_tag,
                    contact_point_id=[0, 2][int(arm_tag == "left")],
                    pre_grasp_dis=0.1,
                ),
                self.back_to_origin(arm_tag=arm_tag.opposite),
            )
        self.move(self.move_by_displacement(arm_tag, z=0.1))
        self.move(
            self.place_actor(
                actor,
                target_pose=target_pose.tolist() + self.quat_of_target_pose,
                arm_tag=arm_tag,
                functional_point_id=0,
                pre_dis=0.09,
                dis=0,
                constrain="align",
            ))
        self.move(self.move_by_displacement(arm_tag, z=0.09))
        self.las_arm = arm_tag
        return arm_tag


    def play_once(self):
        self.las_arm = None

        # 只需要把 bowl2 放到 bowl1 上
        arm_tag = self.move_bowl(self.object, self.middle_bowl.get_pose().p + [0, 0, 0.05])

        self.info["info"] = {
            "{A}": f"002_bowl/base3",
            "{B}": f"002_bowl/base3",
            "{a}": str(arm_tag),
        }
        return self.info
    
    def check_success(self):
        object_pose = self.object.get_pose().p
        middle_bowl_pose = self.middle_bowl.get_pose().p
        eps1 = 0.05
        return (np.all(abs(object_pose[:2] - middle_bowl_pose[:2]) < np.array([eps1, eps1]))
                and self.robot.is_left_gripper_open() and self.robot.is_right_gripper_open())
