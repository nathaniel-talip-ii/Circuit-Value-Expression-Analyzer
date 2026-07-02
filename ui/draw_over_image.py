import detection.component.components as components
import detection.component.value_markers as value_markers
import detection.circuit_frame.mesh as mesh
import ui.settings as settings
import detection.utils as utils
import cv2, numpy

def draw_to_highlight(
        image_path: str,
        mesh_list: list[mesh.Mesh],
        component_list: list[components.Component],
        value_marker_list: list[value_markers.ValueMarker],
        corner_list: numpy.ndarray,
        line_list: numpy.ndarray
) -> numpy.ndarray:
    # make copy of image provided in image_path and draw all info on it
    image = cv2.imread(image_path)

    # some constants for drawing
    component_line_thickness = 2
    component_line_alpha = 0.4

    #-----highlight lines-----
    line_thickness = settings.SETTINGS.get_setting("Drawing Settings", "LINE_THICKNESS")
    if line_thickness > 0:
        for line in line_list:
            line_pt_one = line[0]
            line_pt_two = line[1]

            line_pt_one_tuple = (int(line_pt_one[0]), int(line_pt_one[1]))
            line_pt_two_tuple = (int(line_pt_two[0]), int(line_pt_two[1]))

            cv2.line(
                image, line_pt_one_tuple, line_pt_two_tuple,
                [0,255,255],
                line_thickness
            )

    #-----highlight meshes-----
    mesh_img_overlay = image.copy()
    mesh_line_thickness = 2
    mesh_line_alpha = 0.5
    mesh_color = (0, 255, 0)

    for current_mesh_index, current_mesh in enumerate(mesh_list):
        mesh_points_poly = utils.to_valid_polygon(current_mesh.coord_list)
        if mesh_points_poly is None: continue

        mesh_center_point = mesh_points_poly.centroid
        if not mesh_points_poly.covers(mesh_center_point):
            mesh_center_point = mesh_points_poly.representative_point()

        mesh_radius = int(mesh_points_poly.exterior.distance(mesh_center_point) * 0.65)
        if mesh_radius < 8: continue

        mesh_center = (
            int(mesh_center_point.x),
            int(mesh_center_point.y)
        )

        # clockwise arrow for arrow to indicate current
        cv2.ellipse(
            mesh_img_overlay,
            mesh_center,
            (mesh_radius, mesh_radius),
            0,
            40,
            320,
            mesh_color,
            mesh_line_thickness
        )

        arrow_tip_angle = numpy.deg2rad(320)
        arrow_tip = (
            int(mesh_center[0] + mesh_radius * numpy.cos(arrow_tip_angle)),
            int(mesh_center[1] + mesh_radius * numpy.sin(arrow_tip_angle))
        )

        arrow_prev_angle = arrow_tip_angle - numpy.deg2rad(12)
        arrow_prev_point = (
            mesh_center[0] + mesh_radius * numpy.cos(arrow_prev_angle),
            mesh_center[1] + mesh_radius * numpy.sin(arrow_prev_angle)
        )

        arrow_direction = numpy.asarray([
            arrow_tip[0] - arrow_prev_point[0],
            arrow_tip[1] - arrow_prev_point[1]
        ], dtype=float)
        arrow_direction_norm = numpy.linalg.norm(arrow_direction)
        if arrow_direction_norm == 0:
            continue

        arrow_direction = arrow_direction / arrow_direction_norm
        arrow_direction_angle = numpy.arctan2(arrow_direction[1], arrow_direction[0])

        arrow_head_length = max(6, mesh_radius // 3)
        arrow_head_angle = numpy.deg2rad(25)

        left_head = (
            int(arrow_tip[0] - arrow_head_length * numpy.cos(arrow_direction_angle - arrow_head_angle)),
            int(arrow_tip[1] - arrow_head_length * numpy.sin(arrow_direction_angle - arrow_head_angle))
        )
        right_head = (
            int(arrow_tip[0] - arrow_head_length * numpy.cos(arrow_direction_angle + arrow_head_angle)),
            int(arrow_tip[1] - arrow_head_length * numpy.sin(arrow_direction_angle + arrow_head_angle))
        )

        cv2.line(mesh_img_overlay, left_head, arrow_tip, mesh_color, mesh_line_thickness)
        cv2.line(mesh_img_overlay, right_head, arrow_tip, mesh_color, mesh_line_thickness)

        # mesh name
        mesh_label = f"I{current_mesh_index}"

        mesh_label_size, mesh_label_baseline = cv2.getTextSize(
            mesh_label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            2
        )
        mesh_label_origin = (
            int(mesh_center[0] - (mesh_label_size[0] / 2)),
            int(mesh_center[1] + ((mesh_label_size[1] - mesh_label_baseline) / 2))
        )

        cv2.putText(
            mesh_img_overlay,
            mesh_label,
            mesh_label_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            mesh_color,
            2,
            cv2.LINE_AA
        )

    image = cv2.addWeighted(mesh_img_overlay, mesh_line_alpha, image, 1 - mesh_line_alpha, 0)

    #-----highlight components-----
    # create segmentation overlay for transparency
    component_seg_img_overlay = image.copy()

    # same but for obb overlay
    component_obb_img_overlay = image.copy()

    # finally for value
    component_value_overlay = image.copy()

    # iterate over components
    for listed_component in component_list:
        # get segmentation info from the current component in loop
        component_seg_points = listed_component.coord_list
        component_seg_points_len = len(component_seg_points)
        component_obb_points = listed_component.box_corners
        component_obb_points_len = len(component_obb_points)
        component_values = listed_component.value_box_corners
        component_values_len = len(component_values)
        component_color = listed_component.component_type.color

        # iterate over segmentation points
        for point_index in range(component_seg_points_len):
            # get point and next point, both will be used to make lines
            component_point = component_seg_points[point_index]
            next_component_point = component_seg_points[point_index + 1] if (point_index + 1) < component_seg_points_len else component_seg_points[0]

            # make tuples from both points due to how cv works
            component_pt_tuple = (int(component_point[0]), int(component_point[1]))
            next_component_pt_tuple = (int(next_component_point[0]), int(next_component_point[1]))

            # draw on the overlay instead of the image
            cv2.line(component_seg_img_overlay, component_pt_tuple, next_component_pt_tuple, component_color, component_line_thickness)

        # iterate over obb points
        for point_index in range(component_obb_points_len):
            corner_point = component_obb_points[point_index]
            next_corner_point = component_obb_points[point_index + 1] if (point_index + 1) < component_obb_points_len else component_obb_points[0]

            # make tuples from both points due to how cv works
            corner_pt_tuple = (int(corner_point[0]), int(corner_point[1]))
            next_corner_pt_tuple = (int(next_corner_point[0]), int(next_corner_point[1]))

            # draw on the overlay instead of the image
            cv2.line(component_obb_img_overlay, corner_pt_tuple, next_corner_pt_tuple, component_color, component_line_thickness)

        # iterate over values
        for point_index in range(component_values_len):
            # get point and next point, both will be used to make lines
            value_point = component_values[point_index]
            next_value_point = component_values[point_index + 1] if (point_index + 1) < component_values_len else component_values[0]

            # make tuples from both points due to how cv works
            component_pt_tuple = (int(value_point[0]), int(value_point[1]))
            next_component_pt_tuple = (int(next_value_point[0]), int(next_value_point[1]))

            # draw on the overlay instead of the image
            cv2.line(component_value_overlay, component_pt_tuple, next_component_pt_tuple, component_color, component_line_thickness)

    # blend overlay with original image to create transparency
    image = cv2.addWeighted(component_seg_img_overlay, component_line_alpha, image, 1 - component_line_alpha, 0)
    image = cv2.addWeighted(component_obb_img_overlay, component_line_alpha, image, 1 - component_line_alpha, 0)
    image = cv2.addWeighted(component_value_overlay, component_line_alpha, image, 1 - component_line_alpha, 0)

    #-----highlight value markers-----
    # create overlay for value marker
    value_marker_img_overlay = image.copy()

    # iterate over value markers
    for listed_value_marker in value_marker_list:
        listed_value_marker_points = listed_value_marker.box_corners
        listed_value_marker_points_len = len(listed_value_marker_points)

        for point_index in range(listed_value_marker_points_len):
            # get point and next point, both will be used to make lines
            value_marker_point = listed_value_marker_points[point_index]
            next_value_marker_point = listed_value_marker_points[point_index + 1] if (point_index + 1) < listed_value_marker_points_len else listed_value_marker_points[0]

            # make tuples from both points due to how cv works
            value_marker_pt_tuple = (int(value_marker_point[0]), int(value_marker_point[1]))
            next_value_marker_pt_tuple = (int(next_value_marker_point[0]), int(next_value_marker_point[1]))

            # draw on the overlay instead of the image
            cv2.line(value_marker_img_overlay, value_marker_pt_tuple, next_value_marker_pt_tuple, (0, 0, 255), component_line_thickness)

    # blend overlay with original image
    image = cv2.addWeighted(value_marker_img_overlay, component_line_alpha, image, 1 - component_line_alpha, 0)

    #-----highlight corners-----
    corner_radius = settings.SETTINGS.get_setting("Drawing Settings", "CORNER_RADIUS")
    if corner_radius > 0:
        for corner in corner_list:
            corner_pt_tuple = (int(corner[0]), int(corner[1]))
            image = cv2.circle(
                image,
                corner_pt_tuple,
                corner_radius,
                (255, 0, 0), -1
            )

    #-----return value-----
    cv2.imwrite(f"detection/test_circuit_results/final_image.png", image)
    return image
