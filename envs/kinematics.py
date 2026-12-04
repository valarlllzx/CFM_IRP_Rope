"""Position FK and bounded IK with the configured active joints."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares


class Kinematics:
    def __init__(self, env):
        self.model = env.model
        self.data = mj.MjData(self.model)
        self.robot = env.robot
        self.space = env.space
        self.active = self.space.active_joints
        self.site = env.tcp_id
        self.data.qpos[self.robot.qpos] = self.robot.home

    def forward(self, angles):
        self.data.qpos[self.robot.qpos[:self.active]] = angles
        mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy()

    def jacobian(self, angles):
        self.forward(angles)
        mj.mj_comPos(self.model, self.data)
        jac = np.zeros((3, self.model.nv))
        mj.mj_jacSite(self.model, self.data, jac, None, self.site)
        return jac[:, self.robot.dofs[:self.active]]

    def inverse(self, xyz, start=None, tolerance=1e-5):
        initial = self.space.home if start is None else np.clip(start, self.space.lower, self.space.upper)
        result = least_squares(lambda angles: self.forward(angles) - xyz, initial,
                               jac=self.jacobian, bounds=(self.space.lower, self.space.upper),
                               gtol=1e-11)
        if np.linalg.norm(result.fun) > tolerance:
            raise ValueError("TCP target not found within the active joint bounds")
        return result.x
