from . import detect_raw_component_info, detect_raw_text
import detection.utils as utils
import detection.component.value_markers
import ui.settings as settings
import numpy

def cleanup_raw_component_info(
        raw_component_info: list[detect_raw_component_info.ComponentMatchResult],
        value_marker_info: list[detection.component.value_markers.ValueMarker]
) -> list[detect_raw_component_info.ComponentMatchResult]:
    for raw_component in raw_component_info:
        # for safety
        if raw_component is None: continue

        # -----removal of overlaps between raw component and its own raw detected texts-----
        # get lists of raw texts first
        raw_component_raw_text_list = raw_component["raw_detected_text"]

        # get raw component obb corners
        raw_component_corner_list = raw_component["obb_points"]

        # now loop over those lists of raw texts and clean up their contents
        # based on overlap between raw text and component corner list
        new_raw_component_raw_text_list = _remove_text_points_inside_component_points(
            raw_component_raw_text_list,
            raw_component_corner_list
        )

        # set
        raw_component["raw_detected_text"] = new_raw_component_raw_text_list

        # -----removal of value marker and raw text for raw component overlaps-----
        for value_marker in value_marker_info:
            # for safety too
            if value_marker is None: continue

            # get lists of raw texts first
            raw_component_raw_text_list = raw_component["raw_detected_text"]

            # get lists of value marker corners too
            value_marker_corners_list = value_marker.value_corners

            # skip if value_marker_corners_list doesn't exist
            if value_marker_corners_list is None: continue

            # now loop over those lists of raw texts and clean up their contents
            # based on overlap between each raw text
            new_raw_component_raw_text_list = _remove_overriding_text_points(
                raw_component_raw_text_list,
                value_marker_corners_list
            )

            # set
            raw_component["raw_detected_text"] = new_raw_component_raw_text_list

    return raw_component_info

def _remove_overriding_text_points(
        raw_component_raw_text_list : list[detect_raw_text.TextMatchResult],
        value_marker_corners_list : numpy.ndarray
) -> list[detect_raw_text.TextMatchResult]:
    raw_text_indices_to_remove = set()

    for raw_component_raw_text_index, raw_component_raw_text in enumerate(raw_component_raw_text_list):
        # get raw text points for each
        raw_component_raw_text_pts = raw_component_raw_text["text_points"]

        # test for intersection for each
        pts_intersection = utils.intersection_ratio(raw_component_raw_text_pts, value_marker_corners_list)
        if pts_intersection >= settings.SETTINGS.get_setting("Raw Text Detection", "COMPONENT_TEXT_POINTS_MIN_INTERSECTION"):
            raw_text_indices_to_remove.add(raw_component_raw_text_index)

    if not raw_text_indices_to_remove: return raw_component_raw_text_list

    keep_mask = numpy.ones(len(raw_component_raw_text_list), dtype=bool)
    keep_mask[list(raw_text_indices_to_remove)] = False

    return [p for i, p in enumerate(raw_component_raw_text_list) if keep_mask[i]]

def _remove_text_points_inside_component_points(
        raw_component_raw_text_list : list[detect_raw_text.TextMatchResult],
        raw_component_corners_list : numpy.ndarray
) -> list[detect_raw_text.TextMatchResult]:
    raw_text_indices_to_remove = set()

    for raw_component_raw_text_index, raw_component_raw_text in enumerate(raw_component_raw_text_list):
        # get raw text points for each
        raw_component_raw_text_pts = raw_component_raw_text["text_points"]

        # test for intersection for each
        pts_intersection = utils.intersection_ratio(raw_component_raw_text_pts, raw_component_corners_list)
        if pts_intersection >= settings.SETTINGS.get_setting("Raw Text Detection", "COMPONENT_AND_TEXT_POINT_MIN_INTERSECTION"):
            raw_text_indices_to_remove.add(raw_component_raw_text_index)

    if not raw_text_indices_to_remove: return raw_component_raw_text_list

    keep_mask = numpy.ones(len(raw_component_raw_text_list), dtype=bool)
    keep_mask[list(raw_text_indices_to_remove)] = False

    return [p for i, p in enumerate(raw_component_raw_text_list) if keep_mask[i]]