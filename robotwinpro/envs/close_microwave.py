from ._base_task import Base_Task
from .utils import *
import sapien
import math
import numpy as np

class close_microwave(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.model_name = "044_microwave"
        self.model_id = np.random.randint(0, 2)
        self.microwave = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.12, -0.02],
            ylim=[0.15, 0.2],
            zlim=[0.8, 0.8],
            qpos=[0.707, 0, 0, 0.707], 
            fix_root_link=True,
        )
        self.microwave.set_mass(0.01)
        self.microwave.set_properties(0.0, 0.0)

        # 设置初始开门角度：最大角度的 0.7 倍 (加大一点角度，测试长距离推门)
        limits = self.microwave.get_qlimits()
        current_qpos = self.microwave.get_qpos()
        target_open_angle = limits[0][1] * 0.7
        current_qpos[0] = target_open_angle
        self.microwave.set_qpos(current_qpos)

        self.add_prohibit_area(self.microwave)
        self.prohibited_area.append([-0.25, -0.25, 0.25, 0.1])
        
        self.check_arm_function = self.is_left_gripper_close

    # 欧拉角转四元数辅助函数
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
        arm_tag = ArmTag("left")

        # --- 1. 确定接触点（把手）的位置 ---
        # 强制使用 contact_point_id=1 (把手)，因为 ID=0 可能是门板中心，离门轴太近
        # 对于大尺寸微波炉，找准把手至关重要
        try:
            handle_pose = self.microwave.get_contact_point(0)[:3]
            target_id = 1
        except:
            handle_pose = self.microwave.get_contact_point(1)[:3]
            target_id = 0
            
        mw_base_pos = self.microwave.get_pose().p
        
        # --- 2. 计算“推门”的总方向 (Direction) ---
        # 向量：从把手指向底座。这是一个比较通用的“关门”方向。
        direction = mw_base_pos - handle_pose
        direction[2] = 0 
        norm = np.linalg.norm(direction)
        if norm > 1e-6:
            forward_dir = direction / norm
        else:
            forward_dir = np.array([1, 0, 0])

        # --- 3. 计算 Approach 姿态 ---
        # 计算 Yaw 角度：让机械臂正对着推门方向
        angle = np.arctan2(forward_dir[1], forward_dir[0])
        
        # 计算起始位置 (Position)：
        # 【关键修改】加大距离。从之前的 0.12 改为 0.20 (20cm)。
        # 这样机械臂会停在把手“前面”更远的地方，确保是在门的外侧，
        # 避免因为微波炉变大、门变宽而导致机械臂挤在门轴和把手之间。
        start_pos = handle_pose - forward_dir * 0.20
        start_pos[2] = handle_pose[2] # 高度与把手对齐

        # 计算旋转 (Rotation)：保持水平
        quat = self.rpy_to_quat(0, 0, angle)

        # --- 4. 执行移动 (Approach) ---
        # 平移到把手前方的预备点
        self.move(self.move_to_pose(
            arm_tag, 
            sapien.Pose(p=start_pos, q=quat)
        ))

        # --- 5. 闭合夹爪 (Make Fist) ---
        self.move(self.close_gripper(arm_tag=arm_tag))

        # --- 6. 推进 (Push Loop) ---
        # 这里的逻辑是：“闭合夹爪，然后往后推”
        for _ in range(50):
            # 获取当前把手位置
            current_handle_pos = self.microwave.get_contact_point(target_id)[:3]
            
            # 动态计算推力方向：始终指向底座
            curr_dir = mw_base_pos - current_handle_pos
            curr_dir[2] = 0
            curr_norm = np.linalg.norm(curr_dir)
            
            if curr_norm > 1e-6:
                # 每次推 4cm，步子稍微大一点以应对大尺寸
                step = (curr_dir / curr_norm) * 0.04 
            else:
                step = [0, -0.04, 0]

            self.move(self.move_by_displacement(
                arm_tag=arm_tag, 
                x=step[0], 
                y=step[1], 
                z=0.0 
            ))

            if self.check_success():
                break
        
        # --- 7. 撤退 ---
        self.move(self.move_by_displacement(arm_tag=arm_tag, x=0.05, y=0.05))

        self.info["info"] = {
            "{A}": f"{self.model_name}/base{self.model_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self, target_threshold=0.1):
        limits = self.microwave.get_qlimits()
        qpos = self.microwave.get_qpos()
        range_val = limits[0][1] - limits[0][0]
        # 只要角度非常接近 0 就算成功
        is_closed = qpos[0] <= (limits[0][0] + range_val * target_threshold)
        return is_closed