#!/usr/bin/env python3
"""Demo de inferência: monta um vídeo de uma sessão AU-AIR e roda YOLOv8 best.pt.

Pipeline:
  1. Detecta os frames de uma sessão (filename: frame_<SESS>_x_NNN.jpg).
  2. Monta MP4 via ffmpeg (10 fps, taxa nativa do AU-AIR).
  3. Roda model.predict() salvando MP4 com bboxes sobrepostas.

Uso:
    python inference_demo.py \\
        --session 20190905111947 \\
        --weights runs/baseline_auair_50ep/weights/best.pt \\
        --fps 10 --conf 0.25
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")


def build_video(session: str, fps: int, out_mp4: Path) -> Path:
    """Concatena frames .jpg da sessão em MP4 via ffmpeg."""
    frames_dir = FED / "data/auair/images"
    pattern = f"frame_{session}_*.jpg"
    frames = sorted(frames_dir.glob(pattern))
    if not frames:
        sys.exit(f"sessão {session} sem frames em {frames_dir}")
    print(f"  {len(frames)} frames encontrados; duração @ {fps}fps = {len(frames)/fps:.1f}s")

    # Cria listfile pro ffmpeg (filenames absolutos)
    list_file = out_mp4.parent / f"_frames_{session}.txt"
    list_file.write_text("\n".join(f"file '{p}'" for p in frames))

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-r", str(fps),
        "-i", str(list_file),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "23", "-preset", "fast",
        str(out_mp4),
    ]
    print("  ffmpeg encode...")
    subprocess.run(cmd, check=True)
    list_file.unlink()
    return out_mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="20190905111947",
                    help="ID de sessão AU-AIR (14 dígitos)")
    ap.add_argument("--weights", default="runs/baseline_auair_50ep/weights/best.pt")
    ap.add_argument("--fps", type=int, default=10, help="taxa de frames AU-AIR ≈ 10")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="threshold de confiança da detecção")
    ap.add_argument("--out-dir", type=Path, default=FED / "runs/inference_demo")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    input_mp4 = args.out_dir / f"input_{args.session}.mp4"
    if not input_mp4.exists():
        print(f"[1/2] montando vídeo de entrada da sessão {args.session}")
        build_video(args.session, args.fps, input_mp4)
    else:
        print(f"[1/2] vídeo de entrada já existe: {input_mp4.name}")

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = FED / weights
    assert weights.exists(), f"checkpoint não existe: {weights}"

    print(f"[2/2] inferência com {weights.relative_to(FED)} (conf={args.conf})")
    model = YOLO(str(weights))
    results = model.predict(
        source=str(input_mp4),
        save=True,
        save_txt=False,
        conf=args.conf,
        device=0,
        project=str(args.out_dir),
        name=f"pred_{args.session}",
        exist_ok=True,
        stream=False,
        verbose=False,
    )
    # Localiza o MP4 anotado
    out_dir = args.out_dir / f"pred_{args.session}"
    annotated = next(out_dir.glob("*.mp4"), None)
    if annotated:
        print(f"\n[ok] vídeo anotado: {annotated}")
        print(f"     duração: {len(list(out_dir.glob('*.mp4')))} arquivo(s) gerado(s)")
    else:
        print(f"\n[?] não achei MP4 anotado em {out_dir}")
        print(f"    conteúdo: {list(out_dir.iterdir())}")


if __name__ == "__main__":
    main()
