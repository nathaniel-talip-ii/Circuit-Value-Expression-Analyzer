import numpy, cv2, math
from detection.component import components, value_markers
import detection.utils as utils
import ui.settings as settings
from ui.settings import Settings

"""
This uses cv2's built-in Shi-Tomasi detection function. Most of the stuff here
originates from the cv2 documentation with some modifications for the needs of the program

https://docs.opencv.org/4.x/d4/d8c/tutorial_py_shi_tomasi.html
"""
def get_corner_info(
        img_path: str,
        component_list: list[components.Component],
        value_marker_list: list[value_markers.ValueMarker]
) -> numpy.ndarray:
    # get image
    img = cv2.imread(img_path)

    # grey out image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # make a mask, regions to exclude will be defined here
    mask = numpy.ones(img.shape, dtype=numpy.uint8) * 255

    # add components and text info first to mask, they interfere with
    # corner detection of the rest of the circuit
    comp_expansion_for_corner_removal = settings.SETTINGS.get_setting("Corner Detection", "COMPONENT_SCALING_FOR_CORNER_REMOVAL")
    for component in component_list:
        obb_points = component.box_corners
        obb_points_poly = utils.to_valid_polygon(obb_points)
        obb_points_poly = utils.scale_poly_keep_rotation(
            obb_points_poly, component.angle,
            comp_expansion_for_corner_removal, comp_expansion_for_corner_removal
        )
        obb_points = utils.polygon_to_points(obb_points_poly)
        obb_points = numpy.round(obb_points).astype(numpy.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [obb_points], 0)

        value_obb_points = component.value_box_corners
        value_obb_points = numpy.round(value_obb_points).astype(numpy.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [value_obb_points], 0)

    # add value markers and text info to mask for the same reason
    for value_marker in value_marker_list:
        value_marker_points = value_marker.box_corners
        value_marker_points = numpy.round(value_marker_points).astype(numpy.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [value_marker_points], 0)

        value_marker_value_obb_points = value_marker.value_corners
        value_marker_value_obb_points = numpy.round(value_marker_value_obb_points).astype(numpy.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [value_marker_value_obb_points], 0)

    # use cv2 shi-tomasi function
    corners = cv2.goodFeaturesToTrack(
        img, 0,
        settings.SETTINGS.get_setting("Corner Detection", "CORNER_QUALITY_LEVEL"),
        1, mask=mask
    )

    # cleanup corners
    corners = numpy.intp(corners)
    corners = numpy.reshape(corners, (-1, 2))
    corners = _clean_up_corner_info(corners)

    return corners

"""
Sometimes, corner points generated through get_corner_info are congregated
around the intended corner point. In such cases, it's necessary to clean up
by finding a single common point. If only two points are close to each other,
get their midpoint as a line. If it's three ore more points, turn it into a
polygon and use the center point as a new corner point
"""
def _clean_up_corner_info(old_corner_list: numpy.ndarray) -> numpy.ndarray:
    indexes_to_ignore = []
    new_corners = []

    for corner_a_index, corner_a in enumerate(old_corner_list):
        if corner_a_index in indexes_to_ignore: continue
        matched_indices = []

        # -----iterate over corner list a second time-----
        for corner_b_index, corner_b in enumerate(old_corner_list):
            if corner_b_index in indexes_to_ignore: continue

            # get distance between two corner points
            corner_x_dist = int(corner_a[0]) - int(corner_b[0])
            corner_y_dist = int(corner_a[1]) - int(corner_b[1])
            corner_dist = math.sqrt(corner_x_dist ** 2 + corner_y_dist ** 2)
            if corner_dist <= settings.SETTINGS.get_setting("Corner Detection", "CORNER_COMBINATION_MIN_DISTANCE"):
                matched_indices.append(corner_b_index)
                indexes_to_ignore.append(corner_b_index)

        # -----now define the new corner point-----
        # no matched indices somehow, skip
        if len(matched_indices) <= 0: continue
        # only 1 matched index, just add it directly
        if len(matched_indices) == 1:
            new_corners.append(old_corner_list[matched_indices[0]])
        # two matched indices, get midpoint
        elif len(matched_indices) == 2:
            point_one = old_corner_list[matched_indices[0]]
            point_two = old_corner_list[matched_indices[1]]
            midpoint_x = (point_one[0] + point_two[0]) // 2
            midpoint_y = (point_one[1] + point_two[1]) // 2
            new_corners.append([midpoint_x, midpoint_y])
        # three or more matched indices, make polygon and get center
        else:
            points = old_corner_list[matched_indices]
            polygon = utils.to_valid_polygon(points)
            if polygon is None: continue
            points_polygon_centroid = polygon.centroid
            new_corners.append([points_polygon_centroid.x, points_polygon_centroid.y])

    to_return = numpy.array(new_corners)
    to_return = numpy.reshape(to_return, (-1, 2))
    return to_return