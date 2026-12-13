# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Helper functions for Isaac Lab controllers.

This module provides utility functions to help with controller implementations.
"""

import logging
import math
import os
import re
import xml.etree.ElementTree as ET

from pxr import Gf, Usd, UsdPhysics

from ..utils.assets import retrieve_file_path

logger = logging.getLogger(__name__)

_JOINT_AXES = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}


def convert_usd_to_urdf(usd_path: str, output_path: str, force_conversion: bool = True) -> tuple[str, None]:
    """Write a kinematics-only URDF of the articulation in a USD file.

    The URDF carries the links with their mass and inertia, and the revolute, prismatic and fixed joints with
    their axes and limits. It has no geometry, which is all Pinocchio needs for kinematics.

    Args:
        usd_path: Path to the USD file to convert.
        output_path: Directory to save the converted URDF in, under ``urdf/``.
        force_conversion: Whether to convert even if the URDF file already exists.

    Returns:
        A tuple containing the path to the URDF file and the mesh directory, which is always None.

    Raises:
        ValueError: If the articulation has an unsupported joint type, a link with two parent joints, or a revolute
            joint whose axis does not pass through the child link origin.
    """
    urdf_output_dir = os.path.join(output_path, "urdf")
    urdf_output_path = os.path.join(urdf_output_dir, os.path.splitext(os.path.basename(usd_path))[0] + ".urdf")
    if os.path.exists(urdf_output_path) and not force_conversion:
        return urdf_output_path, None

    stage = Usd.Stage.Open(retrieve_file_path(usd_path))
    root = stage.GetDefaultPrim()
    links = {str(prim.GetPath()): prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)}

    robot = ET.Element("robot", name=root.GetName())
    for prim in links.values():
        link = ET.SubElement(robot, "link", name=prim.GetName())
        mass_api = UsdPhysics.MassAPI(prim)
        mass = mass_api.GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
        if mass:
            inertial = ET.SubElement(link, "inertial")
            center = mass_api.GetCenterOfMassAttr().Get() or Gf.Vec3f(0)
            axes = mass_api.GetPrincipalAxesAttr().Get() or Gf.Quatf(1)
            _add_urdf_origin(inertial, _usd_pose(center, axes))
            ET.SubElement(inertial, "mass", value=f"{mass:.9g}")
            d = mass_api.GetDiagonalInertiaAttr().Get() or Gf.Vec3f(0)
            ET.SubElement(
                inertial, "inertia", ixx=f"{d[0]:.9g}", iyy=f"{d[1]:.9g}", izz=f"{d[2]:.9g}", ixy="0", ixz="0", iyz="0"
            )

    children = set()
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        # A joint to the world anchors the root link, which is the URDF root.
        if not body0 or not body1:
            continue
        parent, child = links[str(body0[0])], links[str(body1[0])]
        if child.GetName() in children:
            raise ValueError(f"Link '{child.GetName()}' has more than one parent joint (kinematic loop).")
        children.add(child.GetName())
        frame0 = _usd_pose(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
        frame1 = _usd_pose(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind, typed, scale = "revolute", UsdPhysics.RevoluteJoint(prim), math.pi / 180.0
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind, typed, scale = "prismatic", UsdPhysics.PrismaticJoint(prim), 1.0
        elif prim.IsA(UsdPhysics.FixedJoint):
            kind, typed, scale = "fixed", None, 1.0
        else:
            raise ValueError(f"Unsupported joint type '{prim.GetTypeName()}' at {prim.GetPath()}.")
        element = ET.SubElement(robot, "joint", name=prim.GetName(), type=kind)
        # The URDF child frame is the joint frame: the child link pose in the parent link frame.
        _add_urdf_origin(element, frame1.GetInverse() * frame0)
        ET.SubElement(element, "parent", link=parent.GetName())
        ET.SubElement(element, "child", link=child.GetName())
        if typed is not None:
            axis = frame1.ExtractRotationMatrix().GetTranspose() * _JOINT_AXES[typed.GetAxisAttr().Get()]
            # A URDF joint turns its child about an axis through the child link origin.
            if kind == "revolute" and Gf.Cross(frame1.ExtractTranslation(), axis).GetLength() > 1e-6:
                raise ValueError(f"Joint '{prim.GetPath()}' turns its child about an axis off the child link origin.")
            ET.SubElement(element, "axis", xyz=f"{axis[0]:.9g} {axis[1]:.9g} {axis[2]:.9g}")
            lower, upper = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
            if lower is not None and upper is not None and math.isfinite(lower) and math.isfinite(upper):
                # Pinocchio requires effort and velocity limits; kinematics does not use them.
                ET.SubElement(
                    element,
                    "limit",
                    lower=f"{lower * scale:.9g}",
                    upper=f"{upper * scale:.9g}",
                    effort="0",
                    velocity="0",
                )
            elif kind == "revolute":
                element.set("type", "continuous")
    os.makedirs(urdf_output_dir, exist_ok=True)
    ET.ElementTree(robot).write(urdf_output_path, encoding="unicode")
    return urdf_output_path, None


def _usd_pose(position, rotation) -> Gf.Matrix4d:
    """Return the transform of a USD position and quaternion, in Gf's row-vector convention."""
    pose = Gf.Matrix4d(1.0)
    pose.SetRotateOnly(Gf.Rotation(Gf.Quatd(rotation)))
    pose.SetTranslateOnly(Gf.Vec3d(position))
    return pose


def _add_urdf_origin(element: ET.Element, pose: Gf.Matrix4d) -> None:
    """Add a URDF ``origin`` with the translation and roll-pitch-yaw angles of a transform."""
    t = pose.ExtractTranslation()
    # Gf rows are the images of the local axes, so the column-vector rotation matrix is the transpose.
    r = pose.ExtractRotationMatrix().GetTranspose()
    roll = math.atan2(r[2][1], r[2][2])
    pitch = math.asin(max(-1.0, min(1.0, -r[2][0])))
    yaw = math.atan2(r[1][0], r[0][0])
    ET.SubElement(element, "origin", xyz=f"{t[0]:.9g} {t[1]:.9g} {t[2]:.9g}", rpy=f"{roll:.9g} {pitch:.9g} {yaw:.9g}")


def change_revolute_to_fixed(urdf_path: str, fixed_joints: list[str], verbose: bool = False):
    """Change revolute joints to fixed joints in a URDF file.

    This function modifies a URDF file by changing specified revolute joints to fixed joints.
    This is useful when you want to disable certain joints in a robot model.

    Args:
        urdf_path: Path to the URDF file to modify.
        fixed_joints: List of joint names to convert from revolute to fixed.
        verbose: Whether to print information about the changes being made.
    """
    with open(urdf_path) as file:
        content = file.read()

    for joint in fixed_joints:
        old_str = f'<joint name="{joint}" type="revolute">'
        new_str = f'<joint name="{joint}" type="fixed">'
        if verbose:
            logger.warning(f"Replacing {joint} with fixed joint")
            logger.warning(old_str)
            logger.warning(new_str)
            if old_str not in content:
                logger.warning(f"Error: Could not find revolute joint named '{joint}' in URDF file")
        content = content.replace(old_str, new_str)

    with open(urdf_path, "w") as file:
        file.write(content)


def change_revolute_to_fixed_regex(urdf_path: str, fixed_joints: list[str], verbose: bool = False):
    """Change revolute joints to fixed joints in a URDF file.

    This function modifies a URDF file by changing specified revolute joints to fixed joints.
    This is useful when you want to disable certain joints in a robot model.

    Args:
        urdf_path: Path to the URDF file to modify.
        fixed_joints: List of regular expressions matching joint names to convert from revolute to fixed.
        verbose: Whether to print information about the changes being made.
    """
    with open(urdf_path) as file:
        content = file.read()
    revolute_joints = re.findall(r'<joint name="([^"]+)" type="revolute">', content)
    # convert the revolute joints that match any of the fixed joint patterns
    matched_joints = [joint for joint in revolute_joints if any(re.match(pattern, joint) for pattern in fixed_joints)]
    change_revolute_to_fixed(urdf_path, matched_joints, verbose)
