"""Parser checks only: no fitting, predictions or quality scores on partial sources."""
import argparse
import csv
import io
import json
import resource
import struct
import subprocess
import sys
import tarfile
import time
import wave
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from atlas_paths import dataset_dir
from evidence import check, read, sha


def cam(folder):
    splits, centers = Counter(), defaultdict(set)
    with (folder / "metadata.csv").open() as stream:
        for row in csv.DictReader(stream):
            splits[row["split"]] += 1
            centers[row["center"]].add(row["split"])
            check(row["tumor"] in ("0", "1"), "tumor flag")
    check(splits.total() == 455954 and len(centers) == 5, "patch metadata")
    return {"rows": splits.total(), "split_counts": splits, "centers": len(centers),
            "multiple_split_centers": sum(len(v) > 1 for v in centers.values())}


def speech(path):
    clips, frames = 0, 0
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".wav"):
                continue
            with wave.open(io.BytesIO(archive.extractfile(entry).read())) as audio:
                check((audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) ==
                      (1, 16000, 2), "unexpected audio format")
                n = audio.getnframes()
                check(0 < n and len(audio.readframes(n)) == 2 * n, "short PCM payload")
                clips += 1
                frames += n
    check(clips == 4890, "test archive")
    return {"clips": clips, "frames": frames, "sample_rate": 16000}


def coco(folder):
    content = read(folder / "instances_val2017.json")
    images = {i["id"] for i in content["images"]}
    categories = {c["id"] for c in content["categories"]}
    annotations = content["annotations"]
    check((len(images), len(categories), len(annotations)) == (5000, 80, 36781), "COCO size")
    check(len({a["id"] for a in annotations}) == len(annotations) and all(
        a["image_id"] in images and a["category_id"] in categories and len(a["bbox"]) == 4
        for a in annotations), "annotation join")
    return {"image_metadata": len(images), "categories": len(categories), "annotations": len(annotations)}


def mvtec(folder):
    # Check dimensions, colour types and compressed scanlines; no pixel scoring.
    for name, kind, channels in (("000.png", 2, 3), ("000_mask.png", 0, 1)):
        image = (folder / name).read_bytes()
        check(image[:8] == b"\x89PNG\r\n\x1a\n" and image[12:16] == b"IHDR", "PNG header")
        check(struct.unpack(">2I5B", image[16:29]) == (900, 900, 8, kind, 0, 0, 0), "PNG shape")
        pos, data = 8, bytearray()
        while pos < len(image):
            n = int.from_bytes(image[pos:pos + 4], "big")
            if image[pos+4:pos+8] == b"IDAT":
                data.extend(image[pos+8:pos+8+n])
            pos += n + 12
        check(len(zlib.decompress(data)) == (900 * channels + 1) * 900, "PNG payload")
    return {"image_mask_pairs": 1, "width": 900, "height": 900}


READERS = {"cam": cam, "speech": speech, "coco": coco, "mvtec": mvtec}


def measure(atlas, data, name):
    spec = read(atlas / "docs/datasets" / name / "metadata.json")["native"]
    sample = spec["sample"]
    folder = data / "samples" / name / spec["revision"] / sample["name"]
    pins = sample["range"]["outputs"] if "range" in sample else {
        key: spec["files"][key] for key in sample["files"]}
    for key, pin in pins.items():
        check((folder / key).stat().st_size == pin["bytes"] and sha(folder / key) == pin["sha256"],
              "sample drift")
    source = folder
    if name == "speech":
        # Open only the verified archive, even if a ._*.tar.gz sidecar sorts first.
        source, = (folder / key for key in pins if key.endswith(".tar.gz"))
    start = time.perf_counter()
    report = READERS[name](source)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(**report, bytes=sum(v["bytes"] for v in pins.values()),
                parse_s=time.perf_counter() - start, peak_bytes=rss if sys.platform == "darwin" else rss*1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("--data", help="existing cache; defaults to TABRIVET_DATA_ROOT or <atlas>/data")
    parser.add_argument("--only", choices=READERS)
    args = parser.parse_args()
    data = dataset_dir(args.atlas, args.data)
    if args.only:
        print(json.dumps(measure(args.atlas, data, args.only)))
    else:
        output = {key: json.loads(subprocess.check_output(
            [sys.executable, "-B", __file__, args.atlas, "--data", data, "--only", key], timeout=120))
            for key in READERS}
        print(json.dumps(output, indent=2, allow_nan=False))
