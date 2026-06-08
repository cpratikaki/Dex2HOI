"""
Convert a HUMOTO pickle sequence to FBX format.

Loads a character template FBX, applies per-frame bone animation from the
pickle, loads object FBX models, animates them, and exports as FBX.

Usage (headless Blender):
    blender --background --python pkl_to_fbx.py -- \
        --pkl /path/to/sample.pkl \
        --character_fbx /path/to/character_template.fbx \
        --object_dir /path/to/humoto_objects_0805 \
        --output /path/to/output.fbx \
        --fps 30
"""
import os
import sys
import argparse
import pickle

import bpy
from mathutils import Quaternion as MQuaternion, Euler

# ---------------------------------------------------------------------------
# Helpers (subset of blender_helper.py, inlined to keep the script standalone)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Color palette (must match pytorch3d_render_helper / inference colors)
# ---------------------------------------------------------------------------
# Body: vibrant turquoise, Obj1: vivid golden yellow, Obj2: vivid magenta pink
BODY_COLOR   = (0.15, 0.78, 0.72, 1.0)
OBJECT_COLORS = [
    (1.0, 0.78, 0.0, 1.0),     # vivid golden yellow
    (1.0, 0.18, 0.50, 1.0),    # vivid magenta pink
]


def _make_solid_material(name: str, rgba: tuple):
    """Create (or reuse) a Principled BSDF material with a flat color."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.6
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    return mat


def _override_materials(obj, mat):
    """Replace all material slots on *obj* with *mat*."""
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def clean_scene():
    bpy.ops.wm.read_homefile(use_empty=True)


def _import_fbx(filepath, use_anim=False):
    """Import an FBX file and return the set of newly added objects."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(
        filepath=filepath,
        use_anim=use_anim,
        automatic_bone_orientation=False,
        ignore_leaf_bones=False,
        force_connect_children=False,
        anim_offset=0,
    )
    after = set(bpy.data.objects)
    return after - before


def _get_armature(objects=None):
    if objects is None:
        objects = bpy.data.objects
    for obj in objects:
        if obj.type == "ARMATURE":
            return obj
    return None


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def apply_armature_animation(armature, armature_data, frame_start=1):
    """
    Apply per-frame bone animation from HUMOTO pickle armature data.

    Args:
        armature: Blender armature object (must have matching bone names).
        armature_data: List of per-frame dicts {bone_name: [qw, qx, qy, qz, tx, ty, tz]}.
        frame_start: First frame number in Blender timeline.
    """
    # Ensure armature is active and in POSE mode
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    num_frames = len(armature_data)
    for frame_idx, frame_dict in enumerate(armature_data):
        frame = frame_start + frame_idx
        bpy.context.scene.frame_set(frame)

        for bone_name, values in frame_dict.items():
            if bone_name not in armature.pose.bones:
                continue
            pose_bone = armature.pose.bones[bone_name]

            # HUMOTO format: [qw, qx, qy, qz, tx, ty, tz]
            qw, qx, qy, qz = values[0], values[1], values[2], values[3]
            tx, ty, tz = values[4], values[5], values[6]

            pose_bone.rotation_mode = "QUATERNION"
            pose_bone.rotation_quaternion = (qw, qx, qy, qz)
            pose_bone.location = (tx, ty, tz)

            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            pose_bone.keyframe_insert(data_path="location", frame=frame)

    bpy.ops.object.mode_set(mode="OBJECT")
    return num_frames


def load_and_animate_objects(objects_data, object_dir, frame_start=1):
    """
    Load object FBX models and apply per-frame transforms.

    Args:
        objects_data: Dict {obj_name: [[qw, qx, qy, qz, tx, ty, tz], ...]}.
        object_dir: Root directory containing per-object subdirectories with FBX files.
        frame_start: First frame number.
    """
    for obj_idx, (obj_name, frames) in enumerate(objects_data.items()):
        # Derive the clean object name (strip extensions)
        clean_name = obj_name.split(".")[0]

        # Try to load the object FBX
        fbx_path = os.path.join(object_dir, clean_name, f"{clean_name}.fbx")
        if not os.path.exists(fbx_path):
            print(f"  Warning: Object FBX not found: {fbx_path}, skipping {obj_name}")
            continue

        new_objects = _import_fbx(fbx_path, use_anim=False)
        # Find the mesh among imported objects
        mesh_obj = None
        for obj in new_objects:
            if obj.type == "MESH":
                mesh_obj = obj
                break
        if mesh_obj is None:
            print(f"  Warning: No mesh found in {fbx_path}, skipping {obj_name}")
            continue

        mesh_obj.name = obj_name
        mesh_obj.rotation_mode = "QUATERNION"

        # Override object material to match rendering colors
        obj_rgba = OBJECT_COLORS[obj_idx % len(OBJECT_COLORS)]
        obj_mat = _make_solid_material(f"humoto_obj_{obj_idx}", obj_rgba)
        _override_materials(mesh_obj, obj_mat)

        # Apply per-frame transforms  (pkl data is already Z-up)
        for frame_idx, values in enumerate(frames):
            frame = frame_start + frame_idx
            bpy.context.scene.frame_set(frame)

            qw, qx, qy, qz = values[0], values[1], values[2], values[3]
            tx, ty, tz = values[4], values[5], values[6]

            mesh_obj.rotation_quaternion = (qw, qx, qy, qz)
            mesh_obj.location = (tx, ty, tz)

            mesh_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            mesh_obj.keyframe_insert(data_path="location", frame=frame)


def export_fbx(output_path):
    """Export the full scene as an FBX file with baked animation."""
    bpy.ops.export_scene.fbx(
        filepath=output_path,
        apply_scale_options="FBX_SCALE_ALL",
        bake_space_transform=False,
        object_types={"ARMATURE", "MESH"},
        use_mesh_modifiers=True,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        add_leaf_bones=False,
        path_mode="COPY",
        embed_textures=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Parse arguments: after "--" when run via Blender, or sys.argv[1:] when run directly
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]

    parser = argparse.ArgumentParser(description="Convert HUMOTO pkl to FBX")
    parser.add_argument("--pkl", type=str, required=True,
                        help="Path to the HUMOTO pickle file")
    parser.add_argument("--character_fbx", type=str, required=True,
                        help="Path to the character template FBX")
    parser.add_argument("--object_dir", type=str, default="",
                        help="Path to the object models directory")
    parser.add_argument("--output", type=str, required=True,
                        help="Output FBX file path")
    parser.add_argument("--fps", type=int, default=30,
                        help="Frames per second")
    args = parser.parse_args(argv)

    # Load pickle
    print(f"Loading pickle: {args.pkl}")
    with open(args.pkl, "rb") as fh:
        data = pickle.load(fh)

    armature_data = data.get("armature", [])
    objects_data = data.get("objects", {})
    num_frames = len(armature_data)

    if num_frames == 0:
        print("Error: No armature frames in pickle.")
        sys.exit(1)

    print(f"  Frames: {num_frames}")
    print(f"  Objects: {list(objects_data.keys())}")

    # Setup scene
    clean_scene()
    scene = bpy.context.scene
    scene.render.fps = args.fps
    scene.frame_start = 1
    scene.frame_end = num_frames

    # Load character template
    print(f"Loading character template: {args.character_fbx}")
    char_objects = _import_fbx(args.character_fbx, use_anim=False)
    armature = _get_armature()
    if armature is None:
        print("Error: No armature found in character template FBX.")
        sys.exit(1)

    # Override character mesh colors to match the muted turquoise body
    body_mat = _make_solid_material("humoto_body", BODY_COLOR)
    for obj in char_objects:
        if obj.type == "MESH":
            _override_materials(obj, body_mat)

    # Apply bone animation
    print("Applying armature animation...")
    apply_armature_animation(armature, armature_data, frame_start=1)

    # Load and animate objects
    if objects_data and args.object_dir:
        print("Loading and animating objects...")
        load_and_animate_objects(objects_data, args.object_dir, frame_start=1)

    # Export
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    print(f"Exporting FBX: {args.output}")
    export_fbx(args.output)
    print("Done.")


if __name__ == "__main__":
    main()
