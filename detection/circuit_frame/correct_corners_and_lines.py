import cv2

from detection.component import components
from detection import utils
import ui.settings as settings
import numpy, shapely, math

"""
line and corner correction basically means ensuring that the lines and corners follow the original
circuit as much as possible and also involves altering them

returns the new line list
"""
def normalize(
        component_list: list[components.Component],
        line_list: numpy.ndarray,
        corner_list: numpy.ndarray
) -> numpy.ndarray:
    # -----step 1: combine lines that are too adjacent to each other-----
    line_list = _combine_adjacent_lines(line_list)

    # -----step 2: create new lines based on intersection of existing lines with components-----
    line_list = _combine_lines_crossing_thru_component(component_list, line_list)

    # -----step 3: create new lines based on corner info and if a corner is next to or in a line-----
    line_list = _position_lines_to_corners(corner_list, line_list)

    return line_list

def _combine_adjacent_lines(line_list: numpy.ndarray) -> numpy.ndarray:
    # a 2d array containing indexes of lines from line_list to group together into
    line_index_groups_to_combine = []

    for line_a_index, line_a_coords in enumerate(line_list):
        # for safety
        if line_a_coords is None: continue

        # exclude indexes already listed in line_index_groups_to_combine
        if any(line_a_index in index_group for index_group in line_index_groups_to_combine): continue

        # create the initial group, whose initial member is the current line_a_index
        line_index_group = [line_a_index]

        for line_b_index, line_b_coords in enumerate(line_list):
            # skip if both indexes are equal
            if line_a_index == line_b_index: continue

            # for safety and for excluding already removed indexes
            if line_b_coords is None or line_b_index in line_index_group: continue

            # define lines
            line_a = shapely.LineString(line_a_coords)
            line_b = shapely.LineString(line_b_coords)

            # check adjacency between line_a and line_b
            hit_count = 0
            adjacency_step_count = settings.SETTINGS.get_setting("Line Detection", "LINE_ADJACENCY_CHECK_STEP_COUNT")
            for step in range(adjacency_step_count):
                step_percentage = step / adjacency_step_count

                # interpolate on line a
                step_point = line_a.interpolate(line_a.length * step_percentage)

                # create perpendicular line that on that step that intersects line a
                # of length LINE_MIN_PROXIMITY
                (x1, y1), (x2, y2) = line_a_coords[0], line_a_coords[1]
                dx, dy = x2 - x1, y2 - y1
                mag = (dx**2 + dy**2) ** 0.5
                if mag == 0: continue

                px, py = -dy / mag, dx / mag  # unit perpendicular

                line_min_proximity = settings.SETTINGS.get_setting("Line Detection", "LINE_MIN_PROXIMITY")
                perpendicular_line = shapely.LineString([
                    (step_point.x - px * line_min_proximity, step_point.y - py * line_min_proximity),
                    (step_point.x + px * line_min_proximity, step_point.y + py * line_min_proximity),
                ])

                # check if the resulting perpendicular line crosses line b
                if perpendicular_line.intersects(line_b): hit_count += 1 / adjacency_step_count

            line_min_adjacency = settings.SETTINGS.get_setting("Line Detection", "LINE_MIN_ADJACENCY")
            if hit_count >= line_min_adjacency: line_index_group.append(line_b_index)

        # put line_index_group now in line_index_groups_to_combine
        line_index_groups_to_combine.append(line_index_group)

    return _combine_line_lists(line_list, line_index_groups_to_combine)

def _combine_lines_crossing_thru_component(
        component_list: list[components.Component],
        line_list: numpy.ndarray
) -> numpy.ndarray:
    line_index_groups_to_combine = []
    comp_expansion = settings.SETTINGS.get_setting("Line Detection", "COMPONENT_SCALING_FOR_LINE_CROSS_DETECTION")

    for line_a_index, line_a_coords in enumerate(line_list):
        # for safety
        if line_a_coords is None: continue

        # exclude indexes already listed in line_index_groups_to_combine
        if any(line_a_index in index_group for index_group in line_index_groups_to_combine): continue

        # create the initial group, whose initial member is the current line_a_index
        line_index_group = [line_a_index]

        for line_b_index, line_b_coords in enumerate(line_list):
            # skip if both indexes are equal
            if line_a_index == line_b_index: continue

            # for safety and for excluding already removed indexes
            if line_b_coords is None or line_b_index in line_index_group: continue

            # make sure that the two lines to compare are of the same angle
            # within_tolerance is the first flag for combination
            line_a_rotation = _get_line_rotation(line_a_coords)
            line_b_rotation = _get_line_rotation(line_b_coords)
            diff = abs(line_a_rotation - line_b_rotation)
            diff = min(diff, 180 - diff)
            # LINE_ROTATION_CHECK_TOLERANCE
            within_tolerance = diff <= settings.SETTINGS.get_setting("Line Detection", "LINE_ROTATION_CHECK_TOLERANCE")

            # make sure they intersect with the same component
            crossed_same_component = False
            for component in component_list:
                if component is None: continue

                # rescale component a bit first
                component_points_poly = utils.to_valid_polygon(component.box_corners)
                component_points_poly = utils.scale_poly_keep_rotation(
                    component_points_poly, component.angle,
                    comp_expansion, comp_expansion
                )
                rescaled_component_points = utils.polygon_to_points(component_points_poly)

                line_a_component_intersect = utils.line_in_shape_overlap_ratio(line_a_coords, rescaled_component_points)
                line_b_component_intersect = utils.line_in_shape_overlap_ratio(line_b_coords, rescaled_component_points)
                if line_a_component_intersect > 0 and line_b_component_intersect > 0:
                    crossed_same_component = True

            # if they are of around the same angle, combine
            if within_tolerance and crossed_same_component: line_index_group.append(line_b_index)

        # put line_index_group now in line_index_groups_to_combine
        line_index_groups_to_combine.append(line_index_group)

    return _combine_line_lists(line_list, line_index_groups_to_combine)

def _position_lines_to_corners(
        corner_list: numpy.ndarray,
        line_list: numpy.ndarray
) -> numpy.ndarray:
    new_lines = []

    for line_points in line_list:
        # for safety
        if line_points is None: continue

        # expand the line by turning it into a rectangle
        # the line expands upward and downward (relative to rotation) by 5 pixels
        # and is lengthened by 10 pixels on each side
        line = utils.to_valid_line(line_points)
        if line is None: continue
        lengthened_line = utils.extend_line(
            line,
            settings.SETTINGS.get_setting("Line Detection", "LINE_LENGTH_EXTENSION_FOR_CORNER_SNAPPING")
        )
        widened_line = lengthened_line.buffer(
            settings.SETTINGS.get_setting("Line Detection", "LINE_WIDTH_EXTENSION_FOR_CORNER_SNAPPING"),
            cap_style="flat", join_style="mitre"
        )

        # filter corners that are at least inside the widened line at all
        candidate_corners = []
        for corner_points in corner_list:
            if corner_points is None: continue

            corner_point = shapely.Point(corner_points)
            if widened_line.covers(corner_point): candidate_corners.append(corner_points)

        # there must be at least 2 corner points to form a line
        if len(candidate_corners) < 2: continue

        # divide lengthened line into steps
        line_length = lengthened_line.length
        if line_length == 0: continue
        step_count = settings.SETTINGS.get_setting("Line Detection", "LINE_CORNER_SNAPPING_CHECK_STEP_COUNT")
        step_length = line_length / step_count

        # this will store corners in the order they are encountered
        ordered_corners = []

        for step_index in range(step_count):
            step_start_dist = step_index * step_length
            step_end_dist = (step_index + 1) * step_length

            # get the endpoints of this step along the line
            step_start_point = lengthened_line.interpolate(step_start_dist)
            step_end_point = lengthened_line.interpolate(step_end_dist)

            # turn this step segment into its own widened rectangle
            step_line = shapely.LineString([
                (step_start_point.x, step_start_point.y),
                (step_end_point.x, step_end_point.y)
            ])

            step_region = step_line.buffer(
                10,
                cap_style="flat",
                join_style="mitre"
            )

            # find candidate corners inside this step
            step_corners = []
            for corner_xy in candidate_corners:
                if step_region.covers(shapely.Point(corner_xy)):
                    step_corners.append(corner_xy)

            # if no corners found in this step, skip it
            if len(step_corners) == 0: continue

            # use the midpoint of the step so that if multiple corners are found,
            # the closest one to the middle of this step is chosen
            step_mid_dist = step_start_dist + (step_length / 2.0)
            step_mid_point = lengthened_line.interpolate(step_mid_dist)

            chosen_corner = min(
                step_corners,
                key=lambda corner_xy: (
                        (corner_xy[0] - step_mid_point.x) ** 2 +
                        (corner_xy[1] - step_mid_point.y) ** 2
                )
            )

            # avoid repeatedly adding the same corner from neighboring steps
            if len(ordered_corners) == 0 or not numpy.allclose(chosen_corner, ordered_corners[-1]):
                ordered_corners.append(chosen_corner)

        # need at least 2 ordered corners to form one or more lines
        if len(ordered_corners) < 2:
            continue

        # create lines from one ordered corner to the next
        for corner_a, corner_b in zip(ordered_corners[:-1], ordered_corners[1:]):
            if numpy.allclose(corner_a, corner_b):
                continue

            new_lines.append(numpy.array(
                [corner_a, corner_b],
                dtype=corner_list.dtype
            ))

    return numpy.asarray(new_lines, dtype=corner_list.dtype)

def _combine_line_lists(
        line_list: numpy.ndarray,
        line_index_groups_to_combine: list[list[int]]
) -> numpy.ndarray:
    # go over line_index_groups_to_combine, and use the information to recreate line_list
    new_line_list = []
    for index_group in line_index_groups_to_combine:
        # should not happen, but this is for safety purposes
        if len(index_group) <= 0: continue

        # index group with only 1 member, just add to new_line_list
        if len(index_group) == 1: new_line_list.append(line_list[index_group[0]])

        # index group with 2 or more: on both points,
        # get smallest x and y on first point and
        # biggest x and y on second point
        if len(index_group) >= 2:
            first_points = []
            second_points = []

            for index in index_group:
                line = line_list[index]
                first_points.append(line[0])
                second_points.append(line[1])

            new_line_list.append(numpy.array([
                [
                    min(point[0] for point in first_points),
                    min(point[1] for point in first_points),
                ],
                [
                    max(point[0] for point in second_points),
                    max(point[1] for point in second_points),
                ]
            ]))

    return numpy.array(new_line_list)


def _get_line_rotation(line_coords: numpy.ndarray) -> float:
    dx = line_coords[1][0] - line_coords[0][0]
    dy = line_coords[1][1] - line_coords[0][1]
    theta = math.degrees(math.atan2(dx, dy))
    return (theta + 180) % 180