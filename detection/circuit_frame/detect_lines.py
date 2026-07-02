import cv2, tensorflow, numpy
from detection.component import components, value_markers
import detection.utils as utils
import ui.settings as settings

"""
Everything involving line detection used here is derived from this project:

https://github.com/navervision/mlsd
"""

"""
This is for getting information about lines from the image
"""
def get_line_info(
        img_path: str,
        component_list: list[components.Component],
        value_marker_list: list[value_markers.ValueMarker]
) -> numpy.ndarray:
    # initial line prediction
    interpreter = tensorflow.lite.Interpreter(model_path="detection/models/line_detection/M-LSD_512_large_fp32.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # perform line prediction
    lines = _predict_lines(
        cv2.imread(img_path),
        interpreter,
        input_details,
        output_details,
        input_shape=[512, 512],
        score_thr=0.2,
        dist_thr=10,
    )

    # perform line cleanup
    lines = _remove_lines_inside_components(lines, component_list)
    lines = _remove_lines_inside_value_markers(lines, value_marker_list)

    return lines

"""
Initial line prediction function
"""
def _predict_lines(image, interpreter, input_details, output_details,
               input_shape=None, score_thr=0.10, dist_thr=20.0) -> numpy.ndarray:
    if input_shape is None: input_shape = [512, 512]

    h, w, _ = image.shape
    h_ratio, w_ratio = [h / input_shape[0], w / input_shape[1]]

    resized_image = numpy.concatenate(
        [
            cv2.resize(image, (input_shape[0], input_shape[1]), interpolation=cv2.INTER_AREA),
            numpy.ones([input_shape[0], input_shape[1], 1])
        ],
        axis=-1
    )
    batch_image = numpy.expand_dims(resized_image, axis=0).astype('float32')
    interpreter.set_tensor(input_details[0]['index'], batch_image)
    interpreter.invoke()

    pts = interpreter.get_tensor(output_details[0]['index'])[0]
    pts_score = interpreter.get_tensor(output_details[1]['index'])[0]
    vmap = interpreter.get_tensor(output_details[2]['index'])[0]

    start = vmap[:, :, :2]
    end = vmap[:, :, 2:]
    dist_map = numpy.sqrt(numpy.sum((start - end) ** 2, axis=-1))

    segments_list = []
    for center, score in zip(pts, pts_score):
        y, x = center
        distance = dist_map[y, x]
        if score > score_thr and distance > dist_thr:
            disp_x_start, disp_y_start, disp_x_end, disp_y_end = vmap[y, x, :]
            x_start = x + disp_x_start
            y_start = y + disp_y_start
            x_end = x + disp_x_end
            y_end = y + disp_y_end
            segments_list.append([x_start, y_start, x_end, y_end])

    # return shape (0,2,2) for "no lines"
    if not segments_list: return numpy.empty((0, 2, 2), dtype=numpy.float32)

    lines = 2 * numpy.array(segments_list, dtype=numpy.float32)  # 256 -> 512
    lines[:, 0] *= w_ratio
    lines[:, 1] *= h_ratio
    lines[:, 2] *= w_ratio
    lines[:, 3] *= h_ratio

    # Convert (N,4) -> (N,2,2): two endpoints per line
    return lines.reshape(-1, 2, 2)

def _remove_lines_inside_components(
        orig_lines: numpy.ndarray,
        component_list: list[components.Component]
) -> numpy.ndarray:
    indexes_to_remove = set()

    for line_index, line in enumerate(orig_lines):
        for component in component_list:
            # for safety
            if component is None: continue

            # get component corner points
            component_corner_points = component.box_corners

            # now remove
            intersect_ratio = utils.line_in_shape_intersection_ratio(line, component_corner_points)
            if intersect_ratio >= settings.SETTINGS.get_setting("Line Detection", "LINE_COMPONENT_MIN_INTERSECTION"):
                indexes_to_remove.add(line_index)

            # remove from the associated value too
            value_points = component.value_box_corners
            if value_points is None: continue # since this happens last it ok to continue if theres none

            # remove; the min intersection here is extremely low cos there should be no lines in such places
            intersect_ratio = utils.line_in_shape_intersection_ratio(line, value_points)
            if intersect_ratio > settings.SETTINGS.get_setting("Line Detection", "LINE_COMPONENT_TEXT_POINT_MIN_INTERSECTION"):
                indexes_to_remove.add(line_index)

    keep = numpy.ones(len(orig_lines), dtype=bool)
    keep[list(indexes_to_remove)] = False
    return orig_lines[keep]

def _remove_lines_inside_value_markers(
        orig_lines: numpy.ndarray,
        value_marker_list: list[value_markers.ValueMarker]
) -> numpy.ndarray:
    indexes_to_remove = set()

    for line_index, line in enumerate(orig_lines):
        for value_marker in value_marker_list:
            # for safety
            if value_marker is None: continue

            # get value marker corner points
            value_marker_corner_points = value_marker.box_corners

            # now remove
            intersect_ratio = utils.line_in_shape_intersection_ratio(line, value_marker_corner_points)
            if intersect_ratio >= settings.SETTINGS.get_setting("Line Detection", "LINE_VALUE_MARKER_MIN_INTERSECTION"):
                indexes_to_remove.add(line_index)

            # remove from the associated value too
            value_points = value_marker.value_corners
            if value_points is None: continue # since this happens last it ok to continue if theres none

            # remove; the min intersection here is extremely low cos there should be no lines in such places
            intersect_ratio = utils.line_in_shape_intersection_ratio(line, value_points)
            if intersect_ratio > settings.SETTINGS.get_setting("Line Detection", "LINE_COMPONENT_TEXT_POINT_MIN_INTERSECTION"):
                indexes_to_remove.add(line_index)

    keep = numpy.ones(len(orig_lines), dtype=bool)
    keep[list(indexes_to_remove)] = False
    return orig_lines[keep]
