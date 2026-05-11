from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np

class close_cabinet(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags, table_static=False)

    def load_actors(self):
        # 1. 加载柜子模型
        self.model_name = "036_cabinet"
        self.model_id = 46653
        self.cabinet = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[0.155, 0.155],
            rotate_rand=False,
            qpos=[1, 0, 0, 1],
            fix_root_link=True,
        )

        # 2. 初始化环境：将第一个关节（底层抽屉）设为拉开状态 (20cm)
        # 获取关节限制以确保安全
        qlimits = self.cabinet.get_qlimits()
        initial_qpos = self.cabinet.get_qpos()
        # 46653 模型的底层抽屉通常是 index 0
        initial_qpos[1] = 0.12 
        self.cabinet.set_qpos(initial_qpos)

        # 3. 设置禁止区域和属性
        self.cabinet.set_mass(0.1)
        self.add_prohibit_area(self.cabinet, padding=0.01)
        self.prohibited_area.append([-0.15, -0.3, 0.15, 0.3])

    def rpy_to_quat(self, roll, pitch, yaw):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)
        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy
        return [w, x, y, z]

    def play_once(self):
        # 1. 确定手臂（根据柜子位置，通常右臂比较方便）
        arm_tag = ArmTag("right")
        self.arm_tag = arm_tag

        # 2. 夹住把手 (使用原代码中的 grasp_actor 逻辑)
        # self.cabinet 的 functional_point(0) 通常就是底层抽屉的把手
        # pre_grasp_dis 是预抓取距离
        self.move(self.grasp_actor(self.cabinet, arm_tag=arm_tag, pre_grasp_dis=0.05))

        # 3. 往前移动（推回抽屉）
        # 柜子通常位于 +Y 方向，推回抽屉需要沿着 Y 轴正方向移动
        # 我们分步执行以保证平稳
        for _ in range(5):
            self.move(self.move_by_displacement(arm_tag=arm_tag, y=0.04))

        # 4. 松开把手并撤退（可选，保证任务完成后的整洁性）
        self.move(self.open_gripper(arm_tag=arm_tag))
        self.move(self.move_by_displacement(arm_tag=arm_tag, y=-0.1))

        self.info["info"] = {
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self, threshold=0.04):
        # 检查抽屉关节的 qpos 是否接近 0（完全关闭）
        # qlimits[0][0] 通常是 0
        current_qpos = self.cabinet.get_qpos()[1]
        limits = self.cabinet.get_qlimits()[1]
        
        # 判断当前位置是否足够接近关闭限位
        is_closed = current_qpos <= (limits[0] + threshold)
        return is_closed