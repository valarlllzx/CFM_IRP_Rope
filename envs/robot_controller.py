import numpy as np


JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")


class RobotController:
    def __init__(self, model, home, active_joints=3):
        self.home = np.array(home)
        self.active_joints = active_joints
        self.qpos = np.array([model.joint(name).qposadr.item() for name in JOINTS])
        self.dofs = np.array([model.joint(name).dofadr.item() for name in JOINTS])
        self.actuators = np.array([model.actuator(name.removesuffix("_joint")).id for name in JOINTS])

    def command(self, data, active):
        data.ctrl[self.actuators] = np.r_[active, self.home[self.active_joints:]]
