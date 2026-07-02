import detection.utils
import numpy, shapely, shapely.affinity, cv2, easyocr, typing
from numpy import ndarray
import ui.settings as settings


class TextMatchResult(typing.TypedDict):
    text_points: numpy.ndarray
    text: str

"""
Return TextMatchResult
img_path is the path to the image of the circuit to analyze
obb_points is the obb points of the image relative to the image
obb_rotation is the rotation of the obb points
"""
def get_raw_detected_text(
        img_path: str,
        obb_points: numpy.ndarray,
        obb_rotation: float,
        bb_width_expansion: int | None = 0,
        bb_height_expansion: int | None = 0
) -> list[TextMatchResult]:
    img = cv2.imread(img_path)

    # expand the obb area
    obb_area = _expand_obb_area(obb_points, obb_rotation, bb_width_expansion, bb_height_expansion)

    # crop the image to focus on obb area and the points its based on as an unrotated parallelogram
    obb_focused_img, obb_focused_img_points = _focus_image_on_obb_area(img, obb_area)

    # get the best possible strings
    best_possible_strings = _get_easyocr_values(obb_focused_img, img.shape, obb_focused_img_points)

    return best_possible_strings

# obb_points is to be edited so that leftwards and rightwards areas are to be expanded
# thats because its usually where the units usually associated with the values of the
# component tend to be put in. is to be rotation affected too
def _expand_obb_area(
        obb_points: numpy.ndarray,
        angle: float,
        bb_width_expansion: int | None = 0,
        bb_height_expansion: int | None = 0
) -> numpy.ndarray:
    # convert to polygon to make stuff easier
    obb_poly = detection.utils.to_valid_polygon(obb_points)

    # unrotate poly
    unrotated_poly = shapely.affinity.rotate(obb_poly, -angle)

    # figure out the factors to expand by on the x and y axis
    min_x, min_y, max_x, max_y = unrotated_poly.bounds
    width = max_x - min_x
    height = max_y - min_y
    x_factor = (width + 2 * bb_width_expansion) // width
    y_factor = (height + 2 * bb_height_expansion) // height

    # expand leftwards and rightwards
    expanded_poly = shapely.affinity.scale(unrotated_poly, xfact=x_factor, yfact=y_factor)

    # rerotate poly
    rerotated_poly = shapely.affinity.rotate(expanded_poly, angle)

    # convert back for return value
    obb_rotated = shapely.get_coordinates(rerotated_poly)

    return obb_rotated

"""
accepts an image (as a numpy array) and crops the entire image to focus on
where the obb was put in
returns the cropped image as an ndarray and the crop points as a polygon
img is the original image as a cv2 img
obb_area is the area to crop the image to
"""
def _focus_image_on_obb_area(img: numpy.ndarray, obb_area: numpy.ndarray) -> tuple[ndarray, ndarray]:
    # make a polygon from the obb points
    obb_polygon = detection.utils.to_valid_polygon(obb_area)

    # create a parallelogram in which the polygon can fit in
    crop_parallelogram = detection.utils.min_rectangle_from_polygon(obb_polygon)

    # get crop parallelogram points
    crop_parallelogram_points = detection.utils.polygon_to_points(crop_parallelogram)

    # validate the crop parallelogram
    if not _crop_parallelogram_is_valid(crop_parallelogram):
        return img, crop_parallelogram_points

    # order points for perspective transform: tl, tr, br, bl
    sums = crop_parallelogram_points.sum(axis=1)
    diffs = numpy.diff(crop_parallelogram_points, axis=1).reshape(-1)

    tl = crop_parallelogram_points[numpy.argmin(sums)]
    br = crop_parallelogram_points[numpy.argmax(sums)]
    tr = crop_parallelogram_points[numpy.argmin(diffs)]
    bl = crop_parallelogram_points[numpy.argmax(diffs)]

    src_points = numpy.array([tl, tr, br, bl], dtype=numpy.float32)

    # compute output size
    width_a = numpy.linalg.norm(br - bl)
    width_b = numpy.linalg.norm(tr - tl)
    height_a = numpy.linalg.norm(tr - br)
    height_b = numpy.linalg.norm(tl - bl)

    crop_width = int(max(width_a, width_b))
    crop_height = int(max(height_a, height_b))

    if crop_width <= 1 or crop_height <= 1: return img, crop_parallelogram_points

    dst_points = numpy.array(
        [
            [0, 0],
            [crop_width - 1, 0],
            [crop_width - 1, crop_height - 1],
            [0, crop_height - 1],
        ],
        dtype=numpy.float32
    )

    perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    cropped_img = cv2.warpPerspective(img, perspective_matrix, (crop_width, crop_height), flags=cv2.INTER_CUBIC)

    return cropped_img, crop_parallelogram_points

def _crop_parallelogram_is_valid(crop_parallelogram: shapely.Polygon) -> bool:
    # if paralellogram does not exist, return false
    if crop_parallelogram is None: return False

    # if parallelogram is empty, return false
    if crop_parallelogram.is_empty: return False

    # there must be 4 points. if not, its not a parallelogram and return false
    crop_parallelogram_points = numpy.array(crop_parallelogram.exterior.coords, dtype=numpy.float32)
    if crop_parallelogram_points.shape[0] - 1 != 4: # subtract by 1 cos last pt is same as 1st in polygons
        return False

    # once all the checks are passed, go here
    return True

"""
reads the image to return the string closest to the component using easyocr

img is the cropped cv2 image focusing on the component
img_shape is the shape for the full original image
focused_img_points is the crop points that form img as a polygon relative to the original circuit image img was cropped from
"""
def _get_easyocr_values(
        img: numpy.ndarray,
        img_shape : numpy.ndarray,
        focused_img_points : numpy.ndarray
) -> list[TextMatchResult] | None:
    # define return value
    to_return = []

    # grey img
    img_grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #-----create a full image based on img_size and obb_area_upper_left_corner-----
    # create blank, grey colored full image
    full_img = numpy.ones(img_shape, dtype=numpy.uint8) * 255
    full_img = cv2.cvtColor(full_img, cv2.COLOR_BGR2GRAY)

    # get info involving dimensions of img
    overlay_h, overlay_w = img_grey.shape
    overlay_x = int(focused_img_points[0][0])
    overlay_y = int(focused_img_points[0][1])

    # define final bounds on the full image
    full_h, full_w = full_img.shape
    overlay_x_min = numpy.clip(overlay_x, 0, full_w)
    overlay_y_min = numpy.clip(overlay_y, 0, full_h)
    overlay_x_max = numpy.clip(overlay_x + overlay_w, 0, full_w)
    overlay_y_max = numpy.clip(overlay_y + overlay_h, 0, full_h)

    # overlay on full_img
    full_img[overlay_y_min:overlay_y_max, overlay_x_min:overlay_x_max] = img_grey[:overlay_y_max - overlay_y_min, :overlay_x_max - overlay_x_min]

    # (debug) save the image to test_circuit_results
    """
    rand_num = random.randrange(1,999)
    print("num to assign:", rand_num)
    cv2.imwrite(f"test_circuit_results/image_{rand_num}.png", full_img)
    """

    # upscale and thresholding of full_img
    ocr_scale_factor = settings.SETTINGS.get_setting("Raw Text Detection", "OCR_SCALE_FACTOR")
    upscaled = cv2.resize(
        img_grey, None,
        fx=ocr_scale_factor, fy=ocr_scale_factor,
        interpolation=cv2.INTER_CUBIC
    )

    # (debug) save upscaled and cropped image to test_circuit_results
    """
    rand_num = random.randrange(1,999)
    print("num to assign:", rand_num)
    cv2.imwrite(f"test_circuit_results/cropped_image_{rand_num}.png", upscaled)
    """

    # read and get possible values
    reader = easyocr.Reader(['en'])
    possible_values = reader.readtext(upscaled)

    # iterate over possible_values
    for possible_value in possible_values:
        # get text value
        text_value = possible_value[1]

        # check first for presence of alphanumeric characters
        # if there's none, skip
        if not detection.utils.has_alphanumeric_chars(text_value): continue

        # the results here are relative only to the upscaled and cropped image
        value_int_array = possible_value[0]
        value_array = numpy.array([
            (int(value_int_array[0][0]), int(value_int_array[0][1])),
            (int(value_int_array[1][0]), int(value_int_array[1][1])),
            (int(value_int_array[2][0]), int(value_int_array[2][1])),
            (int(value_int_array[3][0]), int(value_int_array[3][1]))
        ], dtype=numpy.int32)
        value_polygon = detection.utils.to_valid_polygon(value_array)

        # (wip) -----unscale and translate to try fit back to original image and return to points-----
        # rescale
        ocr_scale_factor = settings.SETTINGS.get_setting("Raw Text Detection", "OCR_SCALE_FACTOR")
        value_polygon_rescaled = shapely.affinity.scale(
            value_polygon,
            xfact=1 / ocr_scale_factor, yfact=1 / ocr_scale_factor,
            origin=(0, 0)
        )

        # define x and y distance between center of value_polygon and midpoint of overlay
        overlay_mid_w = overlay_w // 2
        overlay_mid_h = overlay_h // 2

        # define dist from center of overlay_poly to center of value_polygon_rescaled
        value_polygon_rescaled_center = value_polygon_rescaled.centroid
        overlay_poly_to_value_poly_x = value_polygon_rescaled_center.x - overlay_mid_w
        overlay_poly_to_value_poly_y = value_polygon_rescaled_center.y - overlay_mid_h

        # change centerpoint of value_polygon_rescaled
        focused_img_poly_center = detection.utils.to_valid_polygon(focused_img_points).centroid
        disp_x = (overlay_poly_to_value_poly_x + focused_img_poly_center.x) - value_polygon_rescaled_center.x
        disp_y = (overlay_poly_to_value_poly_y + focused_img_poly_center.y) - value_polygon_rescaled_center.y

        # final displacement and creation of text points
        value_polygon_repositioned = shapely.affinity.translate(value_polygon_rescaled, disp_x, disp_y)
        text_points = detection.utils.polygon_to_points(value_polygon_repositioned)

        # append to return value
        to_return.append({
            "text_points": text_points,
            "text": text_value
        })

    return to_return