from detection.component import components
import detection.utils as utils
from . import detect_raw_text
import ui.settings as settings
import typing, numpy, ultralytics
from ultralytics.engine.results import Results

"""
Define component match information
"""
class ComponentMatchResult(typing.TypedDict):
    component_type: components.ComponentType
    seg_points: list[numpy.ndarray]
    obb_points: numpy.ndarray
    obb_rotation: float
    raw_detected_text: list[detect_raw_text.TextMatchResult]

def get_raw_component_info(img_path: str) -> list[ComponentMatchResult]:
    seg_info = _get_segmented_info(img_path)
    obb_info = _get_obb_info(img_path)
    return _match_seg_to_obb(img_path, seg_info, obb_info)

"""
return a list with objects that all contain relevant info pertaining to the segmentation model for component detection
"""
def _get_segmented_info(img_path: str):
    model_seg = ultralytics.YOLO(_get_seg_component_model_from_settings())
    seg_results = model_seg.predict(
        source=img_path,
        imgsz=1024,
        show=False,
        save=False,
        line_width=2
    )
    return seg_results[0]

"""
return a list with objects that all contain info pertaining to the obb model for component detection
"""
def _get_obb_info(img_path: str):
    model_obb = ultralytics.YOLO(_get_obb_component_model_from_settings())
    obb_results = model_obb.predict(
        source=img_path,
        imgsz=1024,
        show=False,
        save=False,
        line_width=2
    )
    return obb_results[0]

def _match_seg_to_obb(img_path: str, seg_info: Results | None = None, obb_info: Results | None = None) -> list[ComponentMatchResult]:
    # ---segmentation points---
    if seg_info.masks is None: return []
    seg_points_list = seg_info.masks.xy
    seg_points_list = utils.clean_up_points(
        seg_points_list,
        settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_MIN_SHAPE_OVERLAP"),
        settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_MIN_INTERSECTION")
    )

    # ---obb points---
    if obb_info.obb is None: return []
    obb_points_list = obb_info.obb.xyxyxyxy.cpu().numpy()
    obb_points_list = utils.clean_up_points(
        obb_points_list,
        settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_MIN_SHAPE_OVERLAP"),
        settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_MIN_INTERSECTION")
    )

    # ---find matches---
    matches = []
    for seg_index, seg_points in enumerate(seg_points_list):
        best_match = None
        best_score = -1.0
        for obb_index, obb_points in enumerate(obb_points_list):
            shape_overlap = utils.shape_overlap_ratio(seg_points, obb_points)
            intersection = utils.intersection_ratio(seg_points, obb_points)

            overlap_min = settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_OBB_SEG_MIN_SHAPE_OVERLAP")
            intersection_min = settings.SETTINGS.get_setting("Raw Component Detection", "COMPONENT_OBB_SEG_MIN_INTERSECTION")
            if shape_overlap >= overlap_min or intersection >= intersection_min:
                score = shape_overlap + 0.001 * intersection

                if score > best_score:
                    best_score = score
                    class_ids = seg_info.boxes.cls.cpu().numpy().astype(int)
                    component_class_name = seg_info.names[class_ids[seg_index]]
                    component_type = components.get_component_type(component_class_name)
                    obb_rotation = utils.get_obb_rotation(obb_points)
                    raw_text = detect_raw_text.get_raw_detected_text(
                        img_path, obb_points, obb_rotation,
                        settings.SETTINGS.get_setting("Raw Text Detection", "BOUNDING_BOX_WIDTH_EXPANSION_FOR_TEXT"),
                        settings.SETTINGS.get_setting("Raw Text Detection", "BOUNDING_BOX_HEIGHT_EXPANSION_FOR_TEXT")
                    )

                    best_match = {
                        "component_type": component_type,
                        "seg_points": seg_points,
                        "obb_points": obb_points,
                        "obb_rotation": obb_rotation,
                        "raw_detected_text": raw_text
                    }

        if best_match is not None: matches.append(best_match)

    return matches

def _get_seg_component_model_from_settings() -> str:
    model = settings.SETTINGS.get_setting("Model-Specific", "model")
    if model == "YOLO8": return "detection/models/image_detection/component_seg_v8.pt"
    elif model == "YOLO11": return "detection/models/image_detection/component_seg_v11.pt"
    else: return ""

def _get_obb_component_model_from_settings() -> str:
    model = settings.SETTINGS.get_setting("Model-Specific", "model")
    if model == "YOLO8": return "detection/models/image_detection/component_obb_v8.pt"
    elif model == "YOLO11": return "detection/models/image_detection/component_obb_v11.pt"
    else: return ""