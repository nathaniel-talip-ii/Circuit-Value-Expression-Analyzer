from detection.component import value_markers
import detection.utils as utils
from . import detect_raw_text
import numpy, typing, ultralytics
from ultralytics.engine.results import Results
import ui.settings as settings

"""
Define value marker match information
"""
class ValueMarkerMatchResult(typing.TypedDict):
    value_marker_type: value_markers.ValueMarkerType
    obb_points: numpy.ndarray
    obb_rotation: float
    raw_detected_text: list[detect_raw_text.TextMatchResult]

def get_raw_value_holder_info(img_path: str) -> list[ValueMarkerMatchResult]:
    results = _get_raw_holder_results(img_path)

    return _create_raw_value_holder_results(img_path, results)

"""
return a list with objects that all contain relevant info pertaining to the model for value marker detection
"""
def _get_raw_holder_results(img_path: str):
    model_seg = ultralytics.YOLO(_get_value_marker_model_from_settings())
    seg_results = model_seg.predict(
        source=img_path,
        imgsz=1024,
        show=False,
        save=False,
        line_width=2
    )
    return seg_results[0]

def _create_raw_value_holder_results(img_path: str, result_info: Results | None = None):
    matches = []
    if result_info.obb is None: return matches
    result_points_list = result_info.obb.xyxyxyxy.cpu().numpy()
    result_points_list = utils.clean_up_points(
        result_points_list,
        settings.SETTINGS.get_setting("Raw Value Marker Detection", "VAL_MARKER_COORD_MIN_SHAPE_OVERLAP"),
        settings.SETTINGS.get_setting("Raw Value Marker Detection", "VAL_MARKER_COORD_MIN_INTERSECTION")
    )

    for result_index, result_points in enumerate(result_points_list):
        class_ids = result_info.obb.cls.int()
        class_id_result = int(class_ids[result_index])
        value_holder_class_name = result_info.names[class_id_result]

        value_holder_type = value_markers.get_value_marker_type(value_holder_class_name)
        rotation = utils.get_obb_rotation(result_points)
        raw_text = detect_raw_text.get_raw_detected_text(
            img_path, result_points, rotation,
            settings.SETTINGS.get_setting("Raw Value Marker Detection", "VAL_MARKER_BOUNDING_BOX_WIDTH_EXPANSION")
        )

        matches.append({
            "value_marker_type": value_holder_type,
            "obb_points": result_points,
            "obb_rotation": rotation,
            "raw_detected_text": raw_text
        })

    return matches

def _get_value_marker_model_from_settings() -> str:
    model = settings.SETTINGS.get_setting("Model-Specific", "model")
    if model == "YOLO8": return "detection/models/image_detection/value_marker_obb_v8.pt"
    elif model == "YOLO11": return "detection/models/image_detection/value_marker_obb_v11.pt"
    else: return ""