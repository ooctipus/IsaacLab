* Changed :class:`~isaaclab.sim.converters.MeshConverter` to write USD with trimesh instead of the Isaac Sim asset
  importer. It reads the formats trimesh reads, such as OBJ, STL, PLY and glTF; FBX and texture maps are not converted.
* Changed :func:`~isaaclab.controllers.utils.convert_usd_to_urdf` to write a kinematics-only URDF from the USD
  physics schema instead of using the Isaac Sim URDF exporter. It writes no meshes and returns ``None`` for the mesh
  directory.
