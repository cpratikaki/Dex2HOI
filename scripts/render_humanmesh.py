"""
Unified Blender render script for Dex2HOI outputs

Supports two input modes selected by the --mode flag:

  grab      Load a GRAB-pretrained pipeline .pt file (SMPL-X poses + rigid
            object axis-angle).  

  humoto    Load a HUMOTO two-object .fbx file. 

Run (GRAB — full SMPL-X mesh):
    blender --background --python scripts/render_humanmesh.py -- \\
        --mode grab \\
        --pt_path /path/to/sample.pt \\
        --out_dir /path/to/renders

Run (GRAB — lightweight stick figure, no SMPL mesh):
    blender --background --python scripts/render_humanmesh.py -- \\
        --mode grab \\
        --stick_figure \\
        --pt_path /path/to/sample.pt \\
        --out_dir /path/to/renders

Run (HUMOTO):
    blender --background --python scripts/render_humanmesh.py -- \\
        --mode humoto \\
        --fbx_path /path/to/sample.fbx \\
        --out_dir /path/to/renders

"""

from __future__ import annotations

import argparse
import math
import os
import sys

# ── Path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT    = os.path.dirname(SCRIPT_DIR)

# Inject conda env site-packages so Blender's Python can find torch etc.
_conda_prefix = os.environ.get("CONDA_PREFIX", "")
if _conda_prefix:
    import glob as _glob
    for _sp in _glob.glob(os.path.join(_conda_prefix, "lib", "python*", "site-packages")):
        if _sp not in sys.path:
            sys.path.insert(0, _sp)

for _p in [REPO_ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bpy
import numpy as np
import torch
from mathutils import Euler, Vector

# ── Colours ───────────────────────────────────────────────────────────────────
HUMAN_COLOR  = (0.21, 0.22, 0.25, 1.0)   # charcoal
OBJ1_COLOR   = (0.14, 0.24, 0.24, 1.0)   # muted aquamarine
OBJ2_COLOR   = (0.14, 0.10, 0.22, 1.0)   # dark purple

# ── GRAB-mode constants ───────────────────────────────────────────────────────
MAX_FRAMES      = 10000  # effectively no cap; set lower to truncate long sequences

# ── External paths (GRAB mode) ────────────────────────────────────────────────
SMPLX_MODEL_DIR   = os.environ.get("SMPLX_MODEL_DIR", os.path.join(REPO_ROOT, "data", "datasets", "smpl_models"))
CONTACT_MESHES_DIR = os.path.join(
    REPO_ROOT,
    "data/datasets/GRAB/grab_extracted/grab/contact_meshes",
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Dex2HOI unified Blender renderer v2")
    parser.add_argument("--mode", required=True, choices=["grab", "humoto"],
                        help="Input mode: 'grab' (.pt) or 'humoto' (.fbx)")

    # GRAB mode
    parser.add_argument("--pt_path", default=None, help="[grab] Path to .pt sample file")

    # HUMOTO mode
    parser.add_argument("--fbx_path",          default=None, help="[humoto] Path to .fbx file")
    parser.add_argument("--objects_only",       action="store_true",
                        help="[humoto] Hide human body; render objects only.")
    parser.add_argument("--only_objects",       nargs="+", default=None,
                        help="[humoto] Only render listed mesh names; hide the rest.")
    parser.add_argument("--swap_object_colors", action="store_true",
                        help="[humoto] Swap OBJ1/OBJ2 colour assignment.")
    parser.add_argument("--pngs_only",          action="store_true",
                        help="[humoto] Skip MP4 and export transparent PNGs only.")
    parser.add_argument("--skip_pngs",          action="store_true",
                        help="[humoto] Skip transparent PNG export after MP4.")

    # Shared
    parser.add_argument("--out_dir",    required=True)
    parser.add_argument("--resolution", type=int, default=1280)
    parser.add_argument("--fps",        type=int, default=30)
    parser.add_argument("--human_gender", default="neutral",
                        choices=["neutral", "male", "female"])
    parser.add_argument("--no_object",  action="store_true",
                        help="[grab] Skip object mesh rendering.")
    parser.add_argument("--save_blend", action="store_true")
    parser.add_argument("--test_frame", action="store_true",
                        help="Render only frame 0/start as a PNG preview.")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--taa_render_samples", type=int, default=64)
    parser.add_argument("--stick_figure", action="store_true",
                        help="[grab] Render a lightweight stick figure from SMPL-X joints instead of the full mesh.")
    return parser.parse_args(argv)


# ─────────────────────────────────────────────────────────────────────────────
# Material helpers
# ─────────────────────────────────────────────────────────────────────────────

def _set_bsdf_input(bsdf, name, value):
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def make_human_material(name: str, color_rgba):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    _set_bsdf_input(bsdf, "Base Color",         color_rgba)
    _set_bsdf_input(bsdf, "Roughness",          0.92)
    _set_bsdf_input(bsdf, "Alpha",              1.0)
    _set_bsdf_input(bsdf, "Metallic",           0.0)
    _set_bsdf_input(bsdf, "Specular IOR Level", 0.02)
    _set_bsdf_input(bsdf, "Specular",           0.02)
    _set_bsdf_input(bsdf, "Sheen Weight",       0.3)
    _set_bsdf_input(bsdf, "Sheen Roughness",    0.8)
    _set_bsdf_input(bsdf, "Sheen Tint",         (1.0, 1.0, 1.0, 1.0))
    _set_bsdf_input(bsdf, "Coat Weight",        0.0)
    _set_bsdf_input(bsdf, "Subsurface Weight",  0.0)
    return mat


def make_obj_material(name: str, color_rgba,
                      sheen_weight: float = 1.00,
                      sheen_roughness: float = 0.10):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    _set_bsdf_input(bsdf, "Base Color",         color_rgba)
    _set_bsdf_input(bsdf, "Roughness",          0.92)
    _set_bsdf_input(bsdf, "Alpha",              1.0)
    _set_bsdf_input(bsdf, "Metallic",           0.0)
    _set_bsdf_input(bsdf, "Specular IOR Level", 0.02)
    _set_bsdf_input(bsdf, "Specular",           0.02)
    _set_bsdf_input(bsdf, "Sheen Weight",       sheen_weight)
    _set_bsdf_input(bsdf, "Sheen Roughness",    sheen_roughness)
    _set_bsdf_input(bsdf, "Sheen Tint",         (1.0, 1.0, 1.0, 1.0))
    _set_bsdf_input(bsdf, "Coat Weight",        0.0)
    _set_bsdf_input(bsdf, "Subsurface Weight",  0.0)
    return mat


def apply_material(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    try:
        bpy.ops.object.shade_smooth()
    finally:
        obj.select_set(False)


def apply_material_by_name(name: str, mat):
    obj = bpy.data.objects.get(name) or bpy.data.objects.get(f"Mesh_{name}")
    if obj is None:
        print(f"[WARN] Cannot find object '{name}' to apply material")
        return
    apply_material(obj, mat)


# ─────────────────────────────────────────────────────────────────────────────
# Lighting
# ─────────────────────────────────────────────────────────────────────────────

def setup_lights():
    lights = [
        ("Sun_Key",   ( 0.0, -6.0, 5.0), (40,  0,   0), 2.30, False),
        ("Sun_Fill1", ( 5.0, -3.0, 5.0), (45,  0,  45), 0.70, False),
        ("Sun_Fill2", (-5.0, -3.0, 5.0), (45,  0, -45), 0.45, False),
        ("Sun_Back",  ( 0.0,  5.0, 4.0), (45,  0, 180), 0.30, False),
    ]
    for name, loc, rot_deg, energy, use_shadow in lights:
        data = bpy.data.lights.new(name=name, type="SUN")
        data.energy     = energy
        data.color      = (1.0, 1.0, 1.0)
        data.use_shadow = use_shadow
        obj  = bpy.data.objects.new(name=name, object_data=data)
        obj.location = loc
        obj.rotation_euler = Euler(
            (math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])),
            "XYZ",
        )
        bpy.context.collection.objects.link(obj)


# ─────────────────────────────────────────────────────────────────────────────
# Render setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_render(resolution: int, fps: int, taa_render_samples: int):
    scene = bpy.context.scene
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.engine = (
        "BLENDER_EEVEE_NEXT" if bpy.app.version >= (4, 0, 0) else "BLENDER_EEVEE"
    )
    scene.eevee.taa_render_samples = taa_render_samples
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True
    if hasattr(scene.eevee, "gtao_distance"):
        scene.eevee.gtao_distance = 3
    if hasattr(scene.eevee, "gtao_factor"):
        scene.eevee.gtao_factor = 1.4
    if hasattr(scene.eevee, "use_bloom"):
        scene.eevee.use_bloom         = True
        scene.eevee.bloom_threshold   = 0.60
        scene.eevee.bloom_intensity   = 0.40
        scene.eevee.bloom_radius      = 4.0

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look           = "None"
    scene.view_settings.exposure       = 0.0
    scene.view_settings.gamma          = 1.0

    # White background via compositor alpha-over
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value    = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0

    scene.render.film_transparent = True
    scene.use_nodes = True
    tree  = scene.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()
    rl         = nodes.new("CompositorNodeRLayers")
    comp       = nodes.new("CompositorNodeComposite")
    white      = nodes.new("CompositorNodeRGB")
    white.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    alpha_over = nodes.new("CompositorNodeAlphaOver")
    links.new(white.outputs[0],    alpha_over.inputs[1])
    links.new(rl.outputs["Image"], alpha_over.inputs[2])
    links.new(rl.outputs["Alpha"], alpha_over.inputs[0])
    links.new(alpha_over.outputs[0], comp.inputs[0])

    scene.render.image_settings.file_format        = "FFMPEG"
    scene.render.ffmpeg.format                     = "MPEG4"
    scene.render.ffmpeg.codec                      = "H264"
    scene.render.ffmpeg.constant_rate_factor       = "HIGH"


# ─────────────────────────────────────────────────────────────────────────────
# PNG frame export (shared)
# ─────────────────────────────────────────────────────────────────────────────

def export_png_frames(scene, out_dir: str, stem: str,
                      frame_start: int, frame_end: int, stride: int = 5):
    scene.use_nodes = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode  = "RGBA"
    scene.render.film_transparent           = True

    png_dir = os.path.join(out_dir, stem)
    os.makedirs(png_dir, exist_ok=True)
    indices = list(range(frame_start, frame_end + 1, stride))
    print(f"[INFO] Rendering {len(indices)} transparent PNGs → {png_dir}")
    for f in indices:
        scene.frame_set(f)
        scene.render.filepath = os.path.join(png_dir, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    print(f"[DONE] PNGs in {png_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# ── GRAB mode helpers ─────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def _load_grab_pt(pt_path: str):
    d = torch.load(pt_path, map_location="cpu", weights_only=False)
    return (
        d["smpldata_poses"].float(),
        d["smpldata_trans"].float(),
        d["smpldata_poses_obj"].float(),
        d["smpldata_trans_obj"].float(),
        d.get("object_name", ""),
        d.get("text", ""),
    )


def _build_smpl_joints(poses, transl, human_gender="neutral", betas=None):
    """Return SMPL-X joint positions (T, 55, 3) — faster than full vertex computation."""
    import smplx as smplx_lib
    T = poses.shape[0]
    smplx_model = smplx_lib.create(
        model_path=SMPLX_MODEL_DIR, model_type="smplx", gender=human_gender,
        num_betas=10, use_pca=False, flat_hand_mean=True,
        create_betas=False, create_body_pose=False, create_global_orient=False,
        create_transl=False, create_left_hand_pose=False, create_right_hand_pose=False,
    ).cpu()
    num_betas = smplx_model.num_betas
    dtype = transl.dtype
    if betas is None:
        betas = torch.zeros((T, num_betas), dtype=dtype)
    else:
        betas = betas[..., :num_betas]
        if betas.ndim == 1:
            betas = betas.unsqueeze(0)
        betas = betas[:1].expand(T, -1) if betas.shape[0] != T else betas

    out = smplx_model(
        betas=betas.float(),
        global_orient=poses[:, 0:3].float(),
        body_pose=poses[:, 3:66].float(),
        left_hand_pose=poses[:, 66:111].float(),
        right_hand_pose=poses[:, 111:156].float(),
        transl=transl.float(),
        jaw_pose=torch.zeros((T, 3)),
        leye_pose=torch.zeros((T, 3)),
        reye_pose=torch.zeros((T, 3)),
        expression=torch.zeros((T, 10)),
    )
    joints  = out.joints[:, :55, :].detach().cpu().numpy()  # (T, 55, 3)
    pelvis0 = out.joints[:, 0, :].detach().cpu().numpy()
    joints  = joints + (transl[0].numpy() - pelvis0[0])[None, None, :]
    return joints


def _build_smpl_verts(poses, transl, human_gender="neutral", betas=None):
    import smplx as smplx_lib
    T = poses.shape[0]
    smplx_model = smplx_lib.create(
        model_path=SMPLX_MODEL_DIR, model_type="smplx", gender=human_gender,
        num_betas=10, use_pca=False, flat_hand_mean=True,
        create_betas=False, create_body_pose=False, create_global_orient=False,
        create_transl=False, create_left_hand_pose=False, create_right_hand_pose=False,
    ).cpu()
    num_betas = smplx_model.num_betas
    dtype = transl.dtype
    if betas is None:
        betas = torch.zeros((T, num_betas), dtype=dtype)
    else:
        betas = betas[..., :num_betas]
        if betas.ndim == 1:
            betas = betas.unsqueeze(0)
        betas = betas[:1].expand(T, -1) if betas.shape[0] != T else betas

    out = smplx_model(
        betas=betas.float(),
        global_orient=poses[:, 0:3].float(),
        body_pose=poses[:, 3:66].float(),
        left_hand_pose=poses[:, 66:111].float(),
        right_hand_pose=poses[:, 111:156].float(),
        transl=transl.float(),
        jaw_pose=torch.zeros((T, 3)),
        leye_pose=torch.zeros((T, 3)),
        reye_pose=torch.zeros((T, 3)),
        expression=torch.zeros((T, 10)),
    )
    verts  = out.vertices.detach().cpu().numpy()
    pelvis = out.joints[:, 0, :].detach().cpu().numpy()
    verts  = verts + (transl[0].numpy() - pelvis[0])[None, None, :]
    faces  = np.asarray(smplx_model.faces, dtype=np.int32)
    return verts, faces


def _load_obj_mesh(obj_name: str):
    import trimesh
    ply_path = os.path.join(CONTACT_MESHES_DIR, f"{obj_name}.ply")
    if not os.path.exists(ply_path):
        print(f"[WARN] Object mesh not found: {ply_path}")
        return None, None
    mesh = trimesh.load(ply_path, force="mesh", process=False)
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


def _setup_camera_grab(smpl_verts=None):
    if smpl_verts is not None:
        all_v  = smpl_verts.reshape(-1, 3)
        bmin   = all_v.min(axis=0)
        bmax   = all_v.max(axis=0)
        centre = (bmin + bmax) / 2.0
        body_h = float(bmax[2] - bmin[2])
    else:
        centre = np.array([0.0, 0.0, 0.9])
        body_h = 1.8
    cx, cy, cz = float(centre[0]), float(centre[1]), float(centre[2])
    dist   = body_h * 2.3
    look_z = cz + body_h * 0.10
    cam_z  = cz + body_h * 0.25
    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 55
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (cx, cy - dist, cam_z)
    bpy.context.scene.camera = cam_obj
    direction = Vector((0.0, cy - (cy - dist), look_z - cam_z))
    cam_obj.rotation_euler = direction.normalized().to_track_quat("-Z", "Y").to_euler()


# ─────────────────────────────────────────────────────────────────────────────
# ── HUMOTO mode helpers ───────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def _classify_objects():
    human_meshes, obj_meshes = [], []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.parent and obj.parent.type == "ARMATURE":
            human_meshes.append(obj)
        else:
            obj_meshes.append(obj)
    obj_meshes.sort(key=lambda o: o.name)
    return human_meshes, obj_meshes


def _setup_camera_humoto():
    scene = bpy.context.scene
    arm   = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    positions = []
    if arm:
        orig = scene.frame_current
        step = max(1, (scene.frame_end - scene.frame_start) // 15)
        for f in range(scene.frame_start, scene.frame_end + 1, step):
            scene.frame_set(f)
            positions.append(arm.location.copy())
        scene.frame_set(orig)

    if positions:
        cx = sum(p.x for p in positions) / len(positions)
        cy = sum(p.y for p in positions) / len(positions)
        cz = sum(p.z for p in positions) / len(positions)
    else:
        cx, cy, cz = 0.0, 0.0, 0.9

    look_at  = Vector((cx, cy, cz + 0.5))
    distance = 3.2
    elev     = math.radians(28)
    cam_x    = cx - 0.3
    cam_y    = cy - distance * math.cos(elev)
    cam_z    = look_at.z + distance * math.sin(elev)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 50
    cam_obj  = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = (cam_x, cam_y, cam_z)
    direction = look_at - Vector((cam_x, cam_y, cam_z))
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# ─────────────────────────────────────────────────────────────────────────────
# ── GRAB rendering entry point ────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def run_grab(args):
    from tqdm import tqdm
    from model.blender_utils.visualize_mesh_figure_blender import (
        animate_mesh,
        create_new_blender_object_with_mesh,
    )
    from smplx.lbs import batch_rodrigues
    from pytorch3d.transforms import matrix_to_quaternion

    pt_path = os.path.abspath(args.pt_path)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    stem     = os.path.splitext(os.path.basename(pt_path))[0]
    mp4_path = os.path.join(out_dir, f"{stem}.mp4")
    if args.skip_existing and os.path.exists(mp4_path):
        print(f"[SKIP] {mp4_path}")
        return

    print(f"[INFO] Loading {pt_path}")
    poses, transl, poses_obj, trans_obj, obj_name, text = _load_grab_pt(pt_path)
    T = min(poses.shape[0], MAX_FRAMES)
    poses, transl, poses_obj, trans_obj = (
        poses[:T], transl[:T], poses_obj[:T], trans_obj[:T]
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)

    if args.stick_figure:
        from model.blender_utils.visualize_stick_figure_blender import (
            StickFigure, DefaultSkeletonSizeMap,
        )
        from model.skeletons.smplx_52 import BONE_52_52_INDS, SMPLX_52_144_INDS
        print(f"[INFO] Computing SMPL-X joints for stick figure: {T} frames")
        joints_144 = _build_smpl_joints(poses, transl, args.human_gender)  # (T, 55, 3)
        # Map to 52-joint subset used by HOIDiNi stick figure
        joints_52 = joints_144[:, SMPLX_52_144_INDS, :]  # (T, 52, 3)
        size_map = DefaultSkeletonSizeMap(finger_indices_start=22)
        StickFigure.visualize(
            joints_52,
            bone_list=BONE_52_52_INDS,
            unq_name="grab",
            color=HUMAN_COLOR,
            skeleton_size_map=size_map,
        )
        smpl_verts = joints_144  # use joints for camera framing
        print(f"[INFO] Stick figure: {T} frames")
    else:
        smpl_verts, smpl_faces = _build_smpl_verts(poses, transl, args.human_gender)
        animate_mesh("Human", smpl_faces, smpl_verts, color=HUMAN_COLOR)
        apply_material_by_name("Human", make_human_material("HumanMat", HUMAN_COLOR))
        print(f"[INFO] SMPL-X mesh: {T} frames")

    if not args.no_object and obj_name:
        obj_verts, obj_faces = _load_obj_mesh(obj_name)
        if obj_verts is not None:
            poses_obj_np = poses_obj.detach().cpu().float()
            rot_mats     = batch_rodrigues(poses_obj_np.view(-1, 3)).view(T, 3, 3)
            quats_wxyz   = matrix_to_quaternion(rot_mats).numpy()
            quats_conj   = quats_wxyz * np.array([1, -1, -1, -1], dtype=np.float32)
            trans_np     = trans_obj.detach().cpu().numpy()

            blend_obj = create_new_blender_object_with_mesh(
                "Object", obj_verts, obj_faces, color=OBJ1_COLOR
            )
            blend_obj.rotation_mode = "QUATERNION"
            for frame in tqdm(range(T), desc="animate Object"):
                blend_obj.location            = trans_np[frame]
                blend_obj.rotation_quaternion = quats_conj[frame]
                blend_obj.keyframe_insert("location",            frame=frame)
                blend_obj.keyframe_insert("rotation_quaternion", frame=frame)

            apply_material_by_name("Object", make_obj_material("ObjectMat", OBJ1_COLOR))

    scene = bpy.context.scene
    scene.frame_start = 0
    scene.frame_end   = T - 1

    _setup_camera_grab(smpl_verts)
    setup_lights()
    setup_render(args.resolution, args.fps, args.taa_render_samples)

    meta = bpy.data.texts.new("Metadata")
    meta.write(f"sample: {stem}\nobject: {obj_name}\ntext: {text}\nframes: {T}")

    if args.save_blend:
        blend_path = os.path.join(out_dir, f"{stem}.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        print(f"[INFO] Saved {blend_path}")

    if args.test_frame:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode  = "RGBA"
        scene.frame_set(0)
        png_path = os.path.join(out_dir, f"{stem}_test_frame0.png")
        scene.render.filepath = png_path
        bpy.ops.render.render(write_still=True)
        print(f"[TEST FRAME] {png_path}")
        return

    scene.render.filepath = mp4_path
    print(f"[INFO] Rendering {T} frames → {mp4_path}")
    bpy.ops.render.render(animation=True)
    print(f"[DONE] {mp4_path}")

    export_png_frames(scene, out_dir, stem, frame_start=0, frame_end=T - 1)


# ─────────────────────────────────────────────────────────────────────────────
# ── HUMOTO rendering entry point ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def run_humoto(args):
    fbx_path = os.path.abspath(args.fbx_path)
    out_dir  = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    stem     = os.path.splitext(os.path.basename(fbx_path))[0]
    mp4_path = os.path.join(out_dir, f"{stem}.mp4")
    if args.skip_existing and os.path.exists(mp4_path) and not args.pngs_only:
        print(f"[SKIP] {mp4_path}")
        return

    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[INFO] Importing {fbx_path}")
    bpy.ops.import_scene.fbx(
        filepath=fbx_path, use_anim=True,
        automatic_bone_orientation=False,
        ignore_leaf_bones=False,
        force_connect_children=False,
    )

    scene      = bpy.context.scene
    last_frame = 1
    for action in bpy.data.actions:
        for fc in action.fcurves:
            for kp in fc.keyframe_points:
                if kp.co[0] > last_frame:
                    last_frame = int(kp.co[0])
    scene.frame_start = 1
    scene.frame_end   = last_frame
    print(f"[INFO] Animation: frames 1–{last_frame}")

    human_meshes, obj_meshes = _classify_objects()
    print(f"[INFO] Human meshes: {[o.name for o in human_meshes]}")
    print(f"[INFO] Object meshes: {[o.name for o in obj_meshes]}")

    human_mat = make_human_material("HumanMat", HUMAN_COLOR)
    for obj in human_meshes:
        if args.objects_only:
            obj.hide_render = obj.hide_viewport = True
            if obj.parent:
                obj.parent.hide_render = obj.parent.hide_viewport = True
        else:
            apply_material(obj, human_mat)

    visible_obj_meshes = obj_meshes
    if args.only_objects:
        keep_names = set(args.only_objects)
        visible_obj_meshes = []
        for obj in obj_meshes:
            keep = obj.name in keep_names
            obj.hide_render = obj.hide_viewport = not keep
            if keep:
                visible_obj_meshes.append(obj)

    obj_colors = [OBJ2_COLOR, OBJ1_COLOR] if args.swap_object_colors else [OBJ1_COLOR, OBJ2_COLOR]
    for i, obj in enumerate(visible_obj_meshes):
        mat = make_obj_material(f"Obj{i+1}Mat", obj_colors[i % len(obj_colors)])
        apply_material(obj, mat)

    _setup_camera_humoto()
    setup_lights()
    setup_render(args.resolution, args.fps, args.taa_render_samples)

    if args.test_frame:
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode  = "RGB"
        scene.frame_set(scene.frame_start)
        png_path = os.path.join(out_dir, f"{stem}_test_frame.png")
        scene.render.filepath = png_path
        bpy.ops.render.render(write_still=True)
        print(f"[TEST FRAME] {png_path}")
        return

    if not args.pngs_only:
        scene.render.filepath = mp4_path
        print(f"[INFO] Rendering {last_frame} frames → {mp4_path}")
        bpy.ops.render.render(animation=True)
        print(f"[DONE] {mp4_path}")

    if not args.skip_pngs:
        export_png_frames(scene, out_dir, stem, frame_start=1, frame_end=last_frame)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    if args.mode == "grab":
        if not args.pt_path:
            raise ValueError("--pt_path is required for --mode grab")
        run_grab(args)
    else:
        if not args.fbx_path:
            raise ValueError("--fbx_path is required for --mode humoto")
        run_humoto(args)


if __name__ == "__main__":
    main()
