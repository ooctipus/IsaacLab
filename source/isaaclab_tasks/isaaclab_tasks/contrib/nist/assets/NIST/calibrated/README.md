# Calibrated NIST parts

These assets bake the approved finishes from [PR #20](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/20)
into standard USD Preview Surface materials. `materials.usda` is the shared,
reviewable appearance source. Steel uses metallic 0.90 / roughness 0.27;
dark steel uses 0.85 / 0.30; connector sockets use 0.00 / 0.41.
No runtime Python material overrides are needed.

The input geometry is NVIDIA's Isaac 6.2 Factory/NIST asset set, except the D-sub
parts, which use the adjacent real2sim USDA sources from PR #24. Their black hood
and blue riser materials are retained. Authored black MDL connector details are
converted to Preview Surface using their original diffuse colors, rather than
being replaced with the generic calibrated finish. The taskboard remains the existing
`../Taskboard/nistboard_real2sim.usda`; it is not duplicated here.

The [PR #24 comparison image](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/24)
also shows finishes on Factory assets that the merge does not modify. Matching
the board stations in that image identifies dark M4/M8 nuts and 4/8/12 mm
rectangular pegs, black USB-A, a blue RJ45 socket, and light RJ45 and waterproof
plugs. The authoring tool assigns those finishes using the black and blue
colors authored in #24 and the metallic and roughness values from #20 for
the dark metal. The colors of those additional pieces are visual matches.

`manifest.json` records each input's source and SHA-256, finish, and a digest of
mesh topology and vertices in the original rigid-body frame.

Each asset opens standalone and under a parent reference. The only external
layer reference is to the sibling `materials.usda`. Geometry, collision meshes,
body properties, units and attachment frames retain their source values.
The default prim owns the sole rigid body, providing a stable renderer path
across assembly variants. Original children are nested under `Content` when
needed, preserving their transforms. Contact sensor paths target the asset root.

To regenerate into an isolated directory:

```bash
uv run --extra alphanist-research python -m alpha_nist_tools.author_nist_materials \
  --factory-root "$ISAACSIM_ASSET_ROOT/Isaac/IsaacLab/Factory/NIST" \
  --output /tmp/nist-calibrated
```

The generator verifies unchanged geometry in body coordinates and unchanged
authored body properties before exporting binary USDs. Check source asset hashes
against the manifest when updating the inputs. Render validation is described in
`docs/alphanist.md`; render outputs belong outside the repository.
