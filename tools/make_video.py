"""Build the narrated walkthrough video from video/script.json.

Slides are rendered with Pillow (1920x1080), narration via ElevenLabs TTS
(falls back to macOS `say` if no ELEVENLABS_API_KEY), stitched with ffmpeg.

Usage: .venv/bin/python tools/make_video.py [--voice NAME_OR_ID]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1920, 1080
BG, FG, ACCENT, MUTED = (16, 24, 40), (240, 244, 250), (94, 177, 255), (150, 165, 190)
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
LABEL = "Agentic Data Science with SKILL.md"


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def font(path, size):
    return ImageFont.truetype(path, size)


def render_slide(slide, idx, total, project, out_png):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 12], fill=ACCENT)
    d.text((80, 50), f"{LABEL}  ·  {idx}/{total}", font=font(FONT, 30), fill=MUTED)
    title = textwrap.fill(slide["title"], 42)
    d.multiline_text((80, 100), title, font=font(FONT_B, 64), fill=FG, spacing=10)
    title_h = d.multiline_textbbox((80, 100), title, font=font(FONT_B, 64), spacing=10)[3]
    top = title_h + 50

    image_path = slide.get("image")
    has_img = bool(image_path) and (ROOT / image_path).exists()
    text_w = 760 if has_img else 1700
    y = top
    for b in slide.get("bullets", [])[:5]:
        lines = textwrap.wrap(b, 30 if has_img else 64)
        d.ellipse([84, y + 14, 104, y + 34], fill=ACCENT)
        for ln in lines:
            d.text((130, y), ln, font=font(FONT, 42), fill=FG)
            y += 56
        y += 28

    if has_img:
        im = Image.open(ROOT / image_path).convert("RGB")
        box_w, box_h = W - text_w - 200, H - top - 80
        im.thumbnail((box_w, box_h), Image.LANCZOS)
        x0 = text_w + 120 + (box_w - im.width) // 2
        y0 = top + (box_h - im.height) // 2
        d.rectangle([x0 - 8, y0 - 8, x0 + im.width + 8, y0 + im.height + 8], fill=(255, 255, 255))
        img.paste(im, (x0, y0))
    d.text((80, H - 60), "SJSU CMPE 255 · Midterm · Skills + Multi-Agent Data Science", font=font(FONT, 26), fill=MUTED)
    img.save(out_png)


DEFAULT_VOICE_ID = "yOkKqKIpnYVC7FQVqNmk"  # ElevenLabs "Midhun - Deep Indian Spiritual Narrator"


def resolve_voice(key, voice):
    if not voice:
        return DEFAULT_VOICE_ID
    if len(voice) >= 20 and voice.isalnum():
        return voice
    # Name lookup needs the voices_read permission on the API key.
    r = requests.get("https://api.elevenlabs.io/v1/voices", headers={"xi-api-key": key}, timeout=30)
    r.raise_for_status()
    voices = r.json()["voices"]
    if voice:
        for v in voices:
            if voice.lower() in v["name"].lower():
                print(f"Using voice {v['name']} ({v['voice_id']})")
                return v["voice_id"]
        print(f"Voice '{voice}' not found; available: {[v['name'] for v in voices]}", file=sys.stderr)
        sys.exit(1)
    print(f"Using voice {voices[0]['name']}")
    return voices[0]["voice_id"]


def tts_elevenlabs(key, voice_id, text, out_mp3):
    r = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        headers={"xi-api-key": key, "accept": "audio/mpeg"},
        json={"text": text, "model_id": "eleven_multilingual_v2",
              "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
        timeout=120,
    )
    if r.status_code != 200:
        raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:300]}")
    out_mp3.write_bytes(r.content)


def tts_say(text, out_audio):
    aiff = out_audio.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Samantha", "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), str(out_audio)], check=True)
    aiff.unlink()


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=os.environ.get("ELEVENLABS_VOICE"))
    args = ap.parse_args()
    load_env()
    if not args.voice:
        args.voice = os.environ.get("ELEVENLABS_VOICE")

    slides = json.loads((ROOT / "video" / "script.json").read_text())
    build = ROOT / "video" / "build"
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)

    key = os.environ.get("ELEVENLABS_API_KEY")
    voice_id = resolve_voice(key, args.voice) if key else None
    if not key:
        print("No ELEVENLABS_API_KEY; falling back to macOS say", file=sys.stderr)

    segments = []
    for i, s in enumerate(slides, 1):
        png, mp3, mp4 = build / f"s{i:02d}.png", build / f"s{i:02d}.mp3", build / f"s{i:02d}.mp4"
        render_slide(s, i, len(slides), None, png)
        cache = ROOT / "video" / "tts_cache"
        cache.mkdir(exist_ok=True)
        ck = cache / (hashlib.sha256(f"{voice_id or 'say'}|{s['narration']}".encode()).hexdigest()[:16] + ".mp3")
        if not ck.exists():
            if key:
                tts_elevenlabs(key, voice_id, s["narration"], ck)
            else:
                tts_say(s["narration"], ck)
        shutil.copy(ck, mp3)
        dur = duration(mp3) + 0.8
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(png), "-i", str(mp3),
                        "-af", "apad=pad_dur=0.8", "-t", f"{dur:.2f}", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                        str(mp4)], check=True)
        segments.append(mp4)
        print(f"slide {i}/{len(slides)} {dur:.1f}s")

    lst = build / "list.txt"
    lst.write_text("".join(f"file '{p.name}'\n" for p in segments))
    out = ROOT / "video" / "agentic_ds_skills_walkthrough.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(out)], check=True)
    print(f"Wrote {out} ({duration(out):.0f}s)")


if __name__ == "__main__":
    main()
