import base64
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import os.path as osp
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pycocotools.mask as cocomask
from PIL import Image, ImageDraw
from tqdm import tqdm
try:
    from scipy.ndimage import binary_erosion, binary_dilation
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

from perception_dataset.constants import LABEL_PATH_ENUM
from perception_dataset.deepen.deepen_to_t4_converter import DeepenToT4Converter
from perception_dataset.t4_dataset.annotation_files_generator import AnnotationFilesGenerator
from perception_dataset.utils.label_converter import LabelConverter
from perception_dataset.utils.logger import configure_logger

logger = configure_logger(modname=__name__)

Points2DLike = list[list[list[float]]]


class FastLabel2dToT4Converter(DeepenToT4Converter):
    def __init__(
        self,
        input_base: str,
        output_base: str,
        input_anno_base: str,
        dataset_corresponding: Dict[str, int],
        overwrite_mode: bool,
        description: Dict[str, Dict[str, str]],
        input_bag_base: Optional[str],
        topic_list: Union[Dict[str, List[str]], List[str]],
    ):
        super().__init__(
            input_base,
            output_base,
            input_anno_base,
            dataset_corresponding=None,
            overwrite_mode=overwrite_mode,
            description=description,
            input_bag_base=input_bag_base,
            topic_list=topic_list,
            t4_dataset_dir_name=None,
            ignore_interpolate_label=False,
        )
        self._input_base = Path(input_base)
        self._input_anno_base = Path(input_anno_base)
        self._output_base = Path(output_base)
        # Allow mapping to a single file or list of files per dataset
        self._t4dataset_name_to_merge: Dict[str, Union[str, List[str]]] = dataset_corresponding
        self._camera2idx = description.get("camera_index")
        self._input_anno_files: List[Path] = []
        for f in self._input_anno_base.rglob("*.json"):
            self._input_anno_files.append(f)
        self._label_converter = LabelConverter(
            label_path=LABEL_PATH_ENUM.OBJECT_LABEL,
            attribute_path=LABEL_PATH_ENUM.ATTRIBUTE,
        )

    def convert(self):
        # Load and format Fastlabel annotations
        anno_jsons_dict = self._load_annotation_jsons()
        fl_annotations = self._format_fastlabel_annotation(anno_jsons_dict)

        for t4dataset_name in self._t4dataset_name_to_merge.keys():
            # Check if input directory exists
            input_dir = self._input_base / t4dataset_name
            input_annotation_dir = input_dir / "annotation"
            is_dir_exist = False
            if not osp.exists(input_annotation_dir):
                logger.warning(f"input_dir {input_dir} not exists.")
                continue

            # Check if output directory already exists
            output_dir = self._output_base / t4dataset_name
            output_dir = output_dir / "t4_dataset"
            if self._input_bag_base is not None:
                input_bag_dir = Path(self._input_bag_base) / t4dataset_name
            if osp.exists(output_dir):
                logger.warning(f"{output_dir} already exists.")
                is_dir_exist = True
            if self._overwrite_mode or not is_dir_exist:
                # Remove existing output directory
                shutil.rmtree(output_dir, ignore_errors=True)
                # Copy input data to output directory
                self._copy_data(input_dir, output_dir)
                # Make rosbag
                if self._input_bag_base is not None and not osp.exists(
                    osp.join(output_dir, "input_bag")
                ):
                    self._find_start_end_time(input_dir)
                    self._make_rosbag(str(input_bag_dir), str(output_dir))
            else:
                raise ValueError("If you want to overwrite files, use --overwrite option.")

            # Start converting annotations
            annotation_files_generator = AnnotationFilesGenerator(description=self._description)
            annotation_files_generator.convert_one_scene(
                input_dir=input_dir,
                output_dir=output_dir,
                scene_anno_dict=fl_annotations[t4dataset_name],
                dataset_name=t4dataset_name,
            )

    def _load_annotation_jsons(
        self, t4_datasets: Optional[List[str]] = None, delimiter: Optional[str] = None
    ) -> Dict[str, List[dict[str, Any]]]:
        """Load annotations from all JSON files in the input directory and return as a dictionary."""
        logger.info("Loading annotation JSON files")
        anno_dict = defaultdict(list)

        # Prefer explicit mapping from config: dataset_name -> fastlabel filename
        if t4_datasets is None and self._t4dataset_name_to_merge:
            for dataset_name, filenames in self._t4dataset_name_to_merge.items():
                filenames_list = (
                    filenames if isinstance(filenames, (list, tuple)) else [filenames]
                )
                for filename in filenames_list:
                    file_path = self._input_anno_base / filename
                    if not file_path.exists():
                        logger.warning(f"FastLabel file not found for {dataset_name}: {file_path}")
                        continue
                    with open(file_path) as f:
                        anno_dict[dataset_name].extend(json.load(f))
            return anno_dict

        if t4_datasets is None:
            for file in self._input_anno_files:
                with open(file) as f:
                    anno_dict[file.name] = json.load(f)
            return anno_dict

        pbar = tqdm(total=len(self._input_anno_files), desc="Loading annotation files")
        for file in self._input_anno_files:
            pbar.update(1)
            t4_dataset_name = file.name.split(delimiter)[0]
            for dataset in t4_datasets:
                if dataset in t4_dataset_name:
                    break
            else:
                continue
            with open(file) as f:
                one_label = json.load(f)
                anno_dict[dataset].extend(one_label)
        pbar.close()
        return anno_dict

    def _process_annotation(self, dataset_name, annotation):
        filename: str = annotation["name"].split("/")[-1]
        file_id: int = int(filename.split(".")[0])
        frame_no: int = file_id + 1
        camera = annotation["name"].split("/")[-2]

        width = annotation["width"]
        height = annotation["height"]

        labels = []
        for a in annotation["annotations"]:
            occlusion_state = "occlusion_state.none"
            visibility = "Not available"
            instance_id = ""

            attributes = a.get("attributes") or []
            for att in attributes:
                if att["key"] == "id":
                    instance_id = att["value"]
                if "occlusion_state" in att["key"]:
                    for v in att["value"]:
                        if frame_no in range(v[0], v[1]):
                            occlusion_state = "occlusion_state." + att["key"].split("_")[-1]
                            visibility = self._convert_occlusion_to_visibility(
                                att["key"].split("_")[-1]
                            )
                            break

            category_label = self._label_converter.convert_label(a["title"])
            label_t4_dict = {
                "category_name": category_label,
                "instance_id": instance_id,
                "attribute_names": [occlusion_state],
                "visibility_name": visibility,
            }

            if a["type"] == "bbox":
                label_t4_dict.update(
                    {
                        "two_d_box": a["points"],
                        "sensor_id": self._camera2idx[camera],
                    }
                )
            elif a["type"] == "segmentation":
                try:
                    rle_mask = _rle_from_points(a["points"], width, height)
                    if rle_mask is None:
                        continue
                except Exception as exc:  # defensive: log and skip bad segmentation
                    pts = a.get("points", None)
                    try:
                        shape_info = np.asarray(pts, dtype=object).shape if pts is not None else None
                        sample_preview = (
                            pts[0][:20] if isinstance(pts, list) and pts and isinstance(pts[0], list) else None
                        )
                    except Exception:
                        shape_info = "unavailable"
                        sample_preview = "unavailable"
                    logger.error(
                        f"Failed to encode segmentation for {dataset_name}/{filename}: {exc} "
                        f"points_shape={shape_info} sample={sample_preview}"
                    )
                    continue

                label_t4_dict.update(
                    {
                        "two_d_segmentation": rle_mask,
                        "sensor_id": self._camera2idx[camera],
                    }
                )
                # Always provide a bbox derived from the mask; fallback to polygon if needed
                bbox = _bbox_from_rle(rle_mask)
                if not bbox:
                    bbox = _safe_bbox_from_points(a["points"], width, height)
                if bbox:
                    label_t4_dict["two_d_box"] = bbox
            labels.append(label_t4_dict)

        return dataset_name, file_id, labels

    def _format_fastlabel_annotation(self, annotations: Dict[str, List[Dict[str, Any]]]):
        """
        e.g. of input_anno_file(fastlabel):
        "DBv2.0_1-1.json": [
        {
            "name": "CAM_BACK/0.png",
            "width": 1440,
            "height": 1080,
            "annotations": [
            {
                "type": "bbox",
                "title": "pedestrian.adult",
                "value": "adult",
                "color": "#91EEFB",
                "attributes": [
                {
                    "type": "text",
                    "name": "ID",
                    "key": "id",
                    "value": "cc0cc1eb4cc15118d10ee42f0426cc00"
                },
                {
                    "type": "frameSelect",
                    "name": "Occlusion_State_none",
                    "key": "occlusion_state_none",
                    "value": []
                },
                {
                    "type": "frameSelect",
                    "name": "Occlusion_State_partial",
                    "key": "occlusion_state_partial",
                    "value": [
                    [
                        1,
                        9
                    ]
                    ]
                },
                {
                    "type": "frameSelect",
                    "name": "Occlusion_State_most",
                    "key": "occlusion_state_most",
                    "value": [
                    [
                        10,
                        19
                    ]
                    ]
                }
                ],
                "points": [
                    1221.25,
                    488.44,
                    1275.38,
                    570.47
                ],
                "rotation": 0,
                "autogenerated": false
            },
        },
        ....
        ],
        ....
        """
        fl_annotations: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}

        # Process sequentially for stability (avoid worker crashes)
        for filename, ann_list in sorted(annotations.items()):
            dataset_name: str = Path(filename).stem
            for ann in tqdm(ann_list, desc=f"Processing {dataset_name} labels"):
                try:
                    dataset_name, file_id, labels = self._process_annotation(dataset_name, ann)
                except Exception as exc:
                    logger.error(f"Failed to process annotation for {dataset_name}: {exc}")
                    continue
                if dataset_name not in fl_annotations:
                    fl_annotations[dataset_name] = defaultdict(list)
                for label_t4_dict in labels:
                    fl_annotations[dataset_name][file_id].append(label_t4_dict)

        return fl_annotations


def _rle_from_points(points: Points2DLike, width: int, height: int) -> Dict[str, Any]:
    """Encode points to RLE format mask.

    Points format of 2D segmentation in FastLabel:
    ```
    "points": [
        [
            [...], // outer points (1)
            [...], // hollowed out points (1)
        ],
        [
            [...], // outer points (2)
            [...], // hollowed out points (2)
        ]
    ],
    ```

    Args:
        points (Points2DLike): 2D points, such as `[[[o1, o1, o2, o2, ...], [ho1, ho1, ho2, ho2, ...], ...]]`.
        width (int): Image width.
        height (int): Image height.

    Returns:
        Dict[str, Any]: RLE format mask.
    """
    # rasterize polygons with PIL to avoid degenerate masks
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    for polygon in points:
        if not polygon:
            continue
        # polygon may be flat coords or [outer, hole1, ...]
        if isinstance(polygon[0], (list, tuple, np.ndarray)):
            outer_coords = polygon[0]
            hole_coords_list = polygon[1:]
        else:
            outer_coords = polygon
            hole_coords_list = []

        if len(outer_coords) < 6:  # need at least 3 points
            continue
        draw.polygon(list(map(float, outer_coords)), outline=1, fill=1)
        for hole in hole_coords_list:
            if not hole or len(hole) < 6:
                continue
            draw.polygon(list(map(float, hole)), outline=0, fill=0)

    final_mask = np.array(mask_img, dtype=np.uint8)
    final_mask = _clean_mask(final_mask, min_area=1, iters=0)
    if final_mask.sum() == 0:
        return None

    rle = cocomask.encode(np.asfortranarray(final_mask))
    rle["counts"] = base64.b64encode(rle["counts"]).decode("ascii")
    return rle


def _convert_polygon_to_bbox(polygon: List[int]) -> List[float]:
    """Convert polygon points to bounding box.

    Args:
        polygon: 2D points, such as `[x1, y1, x2, y2 ....]`.

    Returns:
        List[float]: Bounding box in [x1, y1, x2, y2] format.
    """
    x_coords = polygon[0::2]
    y_coords = polygon[1::2]

    xmin = min(x_coords)
    xmax = max(x_coords)
    ymin = min(y_coords)
    ymax = max(y_coords)
    return [xmin, ymin, xmax, ymax]


def _safe_bbox_from_points(points: Points2DLike, width: int, height: int, min_side: int = 4) -> Optional[List[float]]:
    """Derive a bbox covering all sub-polygons (outer and holes), clamped to bounds."""
    if not points:
        return None
    xs: list[float] = []
    ys: list[float] = []

    def _append_coords(poly: Union[List[float], dict]):
        if not poly:
            return
        coords = poly[0] if isinstance(poly[0], (list, tuple, np.ndarray)) else poly
        if len(coords) < 4:
            return
        xs.extend(coords[0::2])
        ys.extend(coords[1::2])

    for polygon in points:
        _append_coords(polygon)

    if not xs or not ys:
        return None

    xmin = max(0, min(xs))
    xmax = min(width - 1, max(xs))
    ymin = max(0, min(ys))
    ymax = min(height - 1, max(ys))
    if xmax - xmin < min_side:
        xmax = min(width - 1, xmin + min_side)
    if ymax - ymin < min_side:
        ymax = min(height - 1, ymin + min_side)
    return [float(xmin), float(ymin), float(xmax), float(ymax)]


def _bbox_from_rle(rle: Dict[str, Any], min_side: int = 4) -> Optional[List[float]]:
    """Decode RLE and compute bbox."""
    try:
        m = cocomask.decode(rle)
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()
        if xmax - xmin < min_side:
            xmax = xmin + min_side
        if ymax - ymin < min_side:
            ymax = ymin + min_side
        return [float(xmin), float(ymin), float(xmax), float(ymax)]
    except Exception:
        return None


def _clean_mask(mask: np.ndarray, min_area: int = 50, iters: int = 1) -> np.ndarray:
    """Apply simple morphology and area filter to reduce noise."""
    if mask is None or mask.size == 0:
        return mask
    m = (mask > 0).astype(np.uint8)
    if _HAS_SCIPY and iters > 0:
        m = binary_erosion(m, iterations=iters)
        m = binary_dilation(m, iterations=iters)
    if m.sum() < min_area:
        return np.zeros_like(m)
    return m
