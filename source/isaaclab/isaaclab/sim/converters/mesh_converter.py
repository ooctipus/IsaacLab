# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import os

import numpy as np

from pxr import Gf, Tf, Usd, UsdGeom, Vt

from ..schemas import schemas
from ..schemas.schemas_cfg import SchemaFragment
from ..spawners.utils import apply_schema_props
from ..utils import delete_prim, export_prim_to_file
from .asset_converter_base import AssetConverterBase
from .mesh_converter_cfg import MeshConverterCfg

logger = logging.getLogger(__name__)


class MeshConverter(AssetConverterBase):
    """Write triangular geometry, display colors, and configured physics properties to USD.

    Scene nodes are baked into mesh coordinates. Texture networks, animation, and skins
    are outside this importer. Format support depends on installed trimesh readers.
    """

    def _convert_asset(self, cfg: MeshConverterCfg):
        import trimesh

        name = Tf.MakeValidIdentifier(os.path.splitext(os.path.basename(cfg.asset_path))[0])
        scene = trimesh.load_scene(cfg.asset_path, process=False)
        parts = scene.dump()
        if len(parts) == 0 or any(not isinstance(part, trimesh.Trimesh) or part.is_empty for part in parts):
            raise ValueError("Expected a scene containing only nonempty triangle meshes.")
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        xform_prim = UsdGeom.Xform.Define(stage, f"/{name}").GetPrim()
        stage.SetDefaultPrim(xform_prim)
        geom_prim = UsdGeom.Xform.Define(stage, f"/{name}/geometry").GetPrim()
        for index, part in enumerate(parts):
            if not np.isfinite(part.vertices).all():
                raise ValueError(f"Mesh {index} contains non-finite coordinates.")
            mesh = UsdGeom.Mesh.Define(stage, f"/{name}/geometry/mesh_{index}")
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(part.vertices, dtype=np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(part.faces), 3, dtype=np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(part.faces, dtype=np.int32).ravel()))
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.asarray(part.bounds, dtype=np.float32)))
            if part.visual.kind in ("vertex", "face"):
                by_face = part.visual.kind == "face"
                rgba = part.visual.face_colors if by_face else part.visual.vertex_colors
                colors = np.ascontiguousarray(rgba[:, :3], dtype=np.float32) / 255.0
                interp = UsdGeom.Tokens.uniform if by_face else UsdGeom.Tokens.vertex
                mesh.CreateDisplayColorPrimvar(interp).Set(Vt.Vec3fArray.FromNumpy(colors))
            elif part.visual.kind == "texture":
                logger.warning("Exporting geometry without texture maps for mesh %s", index)
        # Apply collision schemas throughout the imported mesh hierarchy.
        for mesh_prim in Usd.PrimRange(geom_prim):
            if mesh_prim.IsA(UsdGeom.Mesh):
                # Collider properties such as offset, scale, etc. anchor at this mesh prim.
                if cfg.collision_props is not None:
                    apply_schema_props(
                        cfg.collision_props,
                        str(mesh_prim.GetPath()),
                        schemas.apply_collision_properties,
                        schemas.define_collision_properties,
                        stage,
                    )
                # Add collision mesh
                if cfg.mesh_collision_props is not None:
                    # Transition bridge: route a fragment (or list of fragments) through the new
                    # ``apply_mesh_collision_properties`` family writer; otherwise fall back to the
                    # legacy single-cfg ``define_mesh_collision_properties`` path.
                    mesh_collision_frags = (
                        cfg.mesh_collision_props
                        if isinstance(cfg.mesh_collision_props, (list, tuple))
                        else [cfg.mesh_collision_props]
                    )
                    if all(isinstance(f, SchemaFragment) for f in mesh_collision_frags):
                        schemas.apply_mesh_collision_properties(
                            prim_path=mesh_prim.GetPath(), fragments=mesh_collision_frags, stage=stage
                        )
                    else:
                        schemas.define_mesh_collision_properties(
                            prim_path=mesh_prim.GetPath(), cfg=cfg.mesh_collision_props, stage=stage
                        )
        # Apply translation, rotation, and scale to the Xform
        geom_xform = UsdGeom.Xform(geom_prim)
        geom_xform.ClearXformOpOrder()

        # translation
        translate_op = geom_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
        translate_op.Set(Gf.Vec3d(*cfg.translation))
        # rotation
        orient_op = geom_xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        orient_op.Set(Gf.Quatd(cfg.rotation[3], cfg.rotation[0], cfg.rotation[1], cfg.rotation[2]))
        # scale
        scale_op = geom_xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
        scale_op.Set(Gf.Vec3d(*cfg.scale))

        # Handle instanceable
        # Create a new Xform prim that will be the prototype prim
        if cfg.make_instanceable:
            # Export Xform to a file so we can reference it from all instances
            export_prim_to_file(
                path=os.path.join(self.usd_dir, self.usd_instanceable_meshes_path),
                source_prim_path=geom_prim.GetPath(),
                stage=stage,
            )
            # Delete the original prim that will now be a reference
            geom_prim_path = geom_prim.GetPath().pathString
            delete_prim(geom_prim_path, stage=stage)
            # Update references to exported Xform and make it instanceable
            geom_undef_prim = stage.DefinePrim(geom_prim_path)
            geom_undef_prim.GetReferences().AddReference(self.usd_instanceable_meshes_path, primPath=geom_prim_path)
            geom_undef_prim.SetInstanceable(True)

        # Mass and rigid body properties go on the top-level prim after everything else so that
        # instances of this asset do not unintentionally share them.
        xform_prim_path = str(xform_prim.GetPath())
        if cfg.mass_props is not None:
            apply_schema_props(
                cfg.mass_props, xform_prim_path, schemas.apply_mass_properties, schemas.define_mass_properties, stage
            )
        if cfg.rigid_props is not None:
            apply_schema_props(
                cfg.rigid_props,
                xform_prim_path,
                schemas.apply_rigid_body_properties,
                schemas.define_rigid_body_properties,
                stage,
            )

        stage.GetRootLayer().Export(self.usd_path)
