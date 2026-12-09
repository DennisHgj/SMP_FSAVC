"""Prepare local AVE MP4s for SMP; no downloads or training."""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

SPLITS = ("pretrain.csv", "pretrain_test.csv", "fewshot.csv", "fewshot_test.csv")
SIZE = 224
AUDIO_RATE = 44100


def read_clip_ids(csv_paths):
    ids = set()
    for path in csv_paths:
        with path.open(encoding="utf-8-sig", newline="") as source:
            for line, row in enumerate(csv.reader(source), 1):
                if len(row) < 3 or not re.fullmatch(r"[A-Za-z0-9_()-]+", row[0]):
                    raise ValueError(f"{path}:{line}: invalid annotation or clip ID")
                ids.add(row[0])
    if not ids:
        raise ValueError("No clip IDs found in the annotation CSVs")
    if len({clip.lower() for clip in ids}) != len(ids):
        raise ValueError("Some clip IDs collide on case-insensitive filesystems")
    return sorted(ids)


def find_videos(video_dir, clip_ids, mapping):
    paths = {clip: video_dir / f"{clip}.mp4" for clip in clip_ids}
    if mapping is not None:
        with mapping.open(encoding="utf-8-sig", newline="") as source:
            rows = csv.DictReader(source)
            if rows.fieldnames != ["clip_id", "relative_mp4_path"]:
                raise ValueError("Expected map header: clip_id,relative_mp4_path")
            seen = set()
            for row in rows:
                clip_id, rel = row["clip_id"], Path(row["relative_mp4_path"])
                if clip_id in seen:
                    raise ValueError(f"Duplicate video map row: {clip_id}")
                seen.add(clip_id)
                if rel.is_absolute() or rel.drive or ".." in rel.parts or rel.suffix.lower() != ".mp4":
                    raise ValueError(f"Expected a relative MP4 path for {clip_id}")
                if clip_id in paths:
                    paths[clip_id] = video_dir / rel
    missing = [clip for clip, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing MP4s for {len(missing)} clips (first 10: {', '.join(missing[:10])}). "
            "Use --video-map if filenames differ from the CSV clip IDs."
        )
    return paths


def extract_frames(video, out, cv2):
    out.mkdir()
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot decode video: {video}")
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            count += 1
            frame = cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"Cannot encode frame {count}: {video}")
            (out / f"frame_{count:08d}.jpg").write_bytes(jpeg.tobytes())
        if not count:
            raise RuntimeError(f"No decoded frames: {video}")
        return {"decoded_frames": count, "container_frames": reported, "container_fps": fps}
    finally:
        cap.release()


def extract_audio(video, out, video_file_clip):
    with video_file_clip(str(video), audio_fps=AUDIO_RATE, audio_nbytes=2) as clip:
        if clip.audio is None:
            raise RuntimeError(f"No audio track: {video}")
        with wave.open(str(out) if isinstance(out, Path) else out, "wb") as pcm:
            pcm.setparams((2, 2, AUDIO_RATE, 0, "NONE", "not compressed"))
            count = 0
            for samples in clip.audio.iter_chunks(
                chunksize=2000, fps=AUDIO_RATE, quantize=True, nbytes=2, logger=None
            ):
                if samples.ndim != 2 or samples.shape[1] != 2:
                    raise RuntimeError(f"MoviePy did not return stereo samples: {video}")
                pcm.writeframesraw(samples.astype("<i2", copy=False).tobytes())
                count += len(samples)
            if not count:
                raise RuntimeError(f"No decoded audio samples: {video}")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True,
                        help="Directory containing the four released AVE split CSVs.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for rgb_frames/, audio_files/, and manifest.json.")
    parser.add_argument("--video-map", type=Path,
                        help="Optional CSV: clip_id,relative_mp4_path (under --video-dir).")
    parser.add_argument("--clip-id", action="append",
                        help="Only prepare this annotated clip. Repeat to select several.")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}; choose a new directory.")
    clip_ids = read_clip_ids(args.annotation_root / name for name in SPLITS)
    if args.clip_id:
        unknown = sorted(set(args.clip_id) - set(clip_ids))
        if unknown:
            parser.error(f"Unknown clip IDs: {', '.join(unknown)}")
        clip_ids = sorted(set(args.clip_id))
    paths = find_videos(args.video_dir, clip_ids, args.video_map)

    import cv2
    import moviepy
    from moviepy.config import get_setting
    from moviepy.editor import VideoFileClip

    if moviepy.__version__ != "1.0.3":
        parser.error("This recipe requires MoviePy 1.0.3; see requirements-preprocess.txt.")
    ffmpeg = subprocess.run(
        [get_setting("FFMPEG_BINARY"), "-version"], check=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
    ).stdout.splitlines()[0]
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix=".ave-preprocess-", dir=args.output_dir.parent) as temp:
        prepared = Path(temp) / "cache"
        (prepared / "rgb_frames").mkdir(parents=True)
        (prepared / "audio_files").mkdir()
        for index, (clip_id, video) in enumerate(paths.items(), 1):
            print(f"[{index}/{len(paths)}] {clip_id}", flush=True)
            info = extract_frames(video, prepared / "rgb_frames" / clip_id, cv2)
            if info["container_frames"] > 0 and info["container_frames"] != info["decoded_frames"]:
                print(f"WARNING: {clip_id}: container reports {info['container_frames']} frames, "
                      f"but OpenCV decoded {info['decoded_frames']}.", flush=True)
            info["audio_samples_per_channel"] = extract_audio(
                video, prepared / "audio_files" / f"{clip_id}.wav", VideoFileClip
            )
            results.append({"clip_id": clip_id, **info})
        (prepared / "manifest.json").write_text(json.dumps({
            "opencv": cv2.__version__, "moviepy": moviepy.__version__,
            "ffmpeg": ffmpeg, "clips": results,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        prepared.rename(args.output_dir)
    print(f"Prepared {len(results)} clips in {args.output_dir}")


if __name__ == "__main__":
    main()
