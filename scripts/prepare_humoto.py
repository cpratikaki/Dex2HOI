"""
Cut humoto_0805 processed sequences into fixed-length sub-sequences.

Each long_script segment is split into non-overlapping windows of --max-frames
(last window may be shorter but must be >= --min-frames).  Only windows with
exactly 1 or 2 moving objects are kept.  Moving objects are listed first in the
output YAML, followed by static objects, and num_moving_objects is written so
downstream loaders can find the obj slots of interest.

Usage:
    python scripts/prepare_humoto.py \
        --src /path/to/humoto_0805 \
        --dst data/datasets/HUMOTO \
        --max-frames 60 \
        --min-frames 20
"""

import argparse
import os
import pickle

import numpy as np
import yaml

MOVE_THRESHOLD = 0.01


def get_moving_objects(objects_dict, threshold=MOVE_THRESHOLD):
    """Return (moving_names, static_names), each sorted alphabetically."""
    moving, static = [], []
    for obj_name, frames in objects_dict.items():
        arr = np.array(frames, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            trans = arr[:, 4:]
            if np.abs(trans - trans[0]).max() > threshold:
                moving.append(obj_name)
            else:
                static.append(obj_name)
        else:
            static.append(obj_name)
    return sorted(moving), sorted(static)


def process_sequence(src_dir, seq_name, dst_dir, max_frames, min_frames):
    yaml_path = os.path.join(src_dir, seq_name, f"{seq_name}.yaml")
    pkl_path = os.path.join(src_dir, seq_name, f"{seq_name}.pkl")

    if not os.path.exists(yaml_path) or not os.path.exists(pkl_path):
        return 0, 0

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    long_script = meta.get("long_script") or []
    created = skipped = 0

    for seg in long_script:
        seg_start = seg["start_frame"]  # 1-indexed, inclusive
        seg_end = seg["end_frame"]      # 1-indexed, inclusive

        # Split segment into non-overlapping windows of max_frames
        window_start = seg_start
        while window_start <= seg_end:
            window_end = min(window_start + max_frames - 1, seg_end)
            window_len = window_end - window_start + 1

            if window_len < min_frames:
                break  # remaining tail is too short

            # Slice armature and objects (convert 1-indexed to 0-indexed)
            armature_cut = data["armature"][window_start - 1 : window_end]
            objects_cut = {
                obj: frames[window_start - 1 : window_end]
                for obj, frames in data["objects"].items()
            }

            moving, static = get_moving_objects(objects_cut)
            if len(moving) not in (1, 2):
                window_start += max_frames
                skipped += 1
                continue

            cut_name = f"{seq_name}_{window_start}_{window_end}"
            cut_dir = os.path.join(dst_dir, cut_name)
            os.makedirs(cut_dir, exist_ok=True)

            cut_meta = {
                "name": meta["name"],
                "original_sequence": seq_name,
                "start_frame": 1,
                "end_frame": window_len,
                "original_start": window_start,
                "original_end": window_end,
                "objects": moving + static,
                "num_moving_objects": len(moving),
                "short_script": seg.get("script", ""),
                "scene": meta.get("scene", ""),
            }

            with open(os.path.join(cut_dir, f"{cut_name}.yaml"), "w") as f:
                yaml.dump(cut_meta, f, default_flow_style=False, sort_keys=False)

            cut_data = {"armature": armature_cut, "objects": objects_cut}
            with open(os.path.join(cut_dir, f"{cut_name}.pkl"), "wb") as f:
                pickle.dump(cut_data, f)

            created += 1
            window_start += max_frames

    return created, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--min-frames", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.dst, exist_ok=True)

    seq_names = sorted(
        e for e in os.listdir(args.src)
        if os.path.isdir(os.path.join(args.src, e))
    )
    print(f"Source: {args.src}  ({len(seq_names)} sequences)")
    print(f"Dest:   {args.dst}")
    print(f"Window: {args.min_frames}-{args.max_frames} frames, 1-2 moving objects\n")

    total_created = total_skipped = 0
    for seq_name in seq_names:
        created, skipped = process_sequence(
            args.src, seq_name, args.dst, args.max_frames, args.min_frames
        )
        total_created += created
        total_skipped += skipped
        if created:
            print(f"  {seq_name}: +{created} sequences ({skipped} skipped)")

    print(f"\nDone. Created {total_created} sequences, skipped {total_skipped} windows.")


if __name__ == "__main__":
    main()
