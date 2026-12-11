"""Prepare original COLARP images and polygons for manual relabelling."""

import argparse
import base64
import io
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image


SOURCE_CLASSES = {
    0: "Metal",
    1: "Non-transparent plastic",
    2: "Paper-cardboard",
    3: "Transparent plastic",
}
LABEL_COLOURS = {
    "Metal": "#017c9a",
    "Non-transparent plastic": "#6065ab",
    "Paper-cardboard": "#b37b0b",
    "Transparent plastic": "#0c84bb",
    "Plastic": "#16856d",
    "Cardboard": "#a65628",
}


def build_task(image_path, label_path, split):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        width, height = image.size
        jpeg = io.BytesIO()
        image.save(jpeg, format="JPEG", quality=82, optimize=True)

    image_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode("ascii")
    task = {
        "data": {"image": image_uri, "filename": image_path.name, "original_split": split}
    }
    regions = []
    for row_number, row in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not row.strip():
            continue
        class_id, *values = row.split()
        coordinates = [float(value) for value in values]
        if len(coordinates) < 6 or len(coordinates) % 2 or not all(
            0 <= value <= 1 for value in coordinates
        ):
            raise ValueError(f"{label_path}:{row_number}: invalid YOLO polygon")
        points = [
            [round(x * 100, 8), round(y * 100, 8)]
            for x, y in zip(coordinates[::2], coordinates[1::2])
        ]
        regions.append({
            "id": f"poly_{row_number}",
            "from_name": "material",
            "to_name": "photo",
            "type": "polygonlabels",
            "original_width": width,
            "original_height": height,
            "image_rotation": 0,
            "value": {"points": points, "polygonlabels": [SOURCE_CLASSES[int(class_id)]]},
        })

    if regions:
        task["annotations"] = [{"result": regions}]
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="COLARP directory containing images/ and labels/")
    parser.add_argument("output", type=Path, help="Directory for the Label Studio import files")
    args = parser.parse_args()

    tasks = []
    for split in ("train", "val", "test"):
        images = {
            image.stem: image
            for image in (args.source / "images" / split).iterdir()
            if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
        }
        labels = sorted((args.source / "labels" / split).glob("*.txt"))
        if set(images) != {label.stem for label in labels}:
            raise ValueError(f"{split}: image and label filenames do not match")
        tasks.extend(build_task(images[label.stem], label, split) for label in labels)

    encoded = json.dumps(tasks, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) >= 50_000_000:
        raise ValueError("The Label Studio import exceeds 50 MB. Divide the source into smaller batches.")

    view = ET.Element("View")
    ET.SubElement(view, "Image", name="photo", value="$image", zoom="true")
    labels = ET.SubElement(view, "PolygonLabels", name="material", toName="photo")
    for name, colour in LABEL_COLOURS.items():
        ET.SubElement(labels, "Label", value=name, background=colour)
    ET.indent(view)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "label-config.xml").write_text(ET.tostring(view, encoding="unicode") + "\n", encoding="utf-8")
    (args.output / "colarp-original-polygons.json").write_bytes(encoded)
    print(f"Prepared {len(tasks)} tasks for Label Studio.")


if __name__ == "__main__":
    main()
