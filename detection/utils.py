import numpy, math

from shapely import LineString
from shapely.affinity import rotate, scale
from shapely.geometry import Polygon, box
from shapely.errors import TopologicalError

"""
Converts Nx2 points into a Shapely polygon and fixes minor self-intersections.
Returns None if polygon is invalid/too small.
"""
def to_valid_polygon(poly_xy: numpy.ndarray) -> Polygon | None:
    if poly_xy is None: return None
    poly_xy = numpy.asarray(poly_xy, dtype=float)

    # not valid for polygon
    if poly_xy.ndim != 2 or poly_xy.shape[1] != 2: return None
    # determine if points are upperleft and lowerright of a box
    elif poly_xy.shape[0] == 2: return box(poly_xy[0][0], poly_xy[0][1], poly_xy[1][0], poly_xy[1][1])
    # normal polygon stuff
    else:
        try:
            p = Polygon(poly_xy)
            if not p.is_valid:
                p = p.buffer(0)  # common trick to fix self-intersections
            if p.is_empty or p.area <= 0:
                return None
            return p
        except (ValueError, TopologicalError):
            return None

def to_valid_line(line_xy: numpy.ndarray) -> LineString | None:
    if line_xy is None: return None

    # not valid for line
    if line_xy.ndim != 2 or line_xy.shape[1] != 2: return None
    else: return LineString(line_xy)

def polygon_to_points(poly: Polygon) -> numpy.ndarray:
    # get points
    xx, yy = poly.exterior.coords.xy
    x = xx.tolist()
    y = yy.tolist()
    to_return = numpy.asarray(tuple(zip(x,y)))

    # for some reason, the last points in a polygon is same as the first.
    # it has to be removed during conversion
    polygon_point_count = len(to_return)
    to_return = numpy.delete(to_return, polygon_point_count - 1, axis=0)

    return to_return

def scale_poly_keep_rotation(poly: Polygon, orig_angle: float, width_expansion: float, height_expansion: float) -> Polygon:
    # unrotate poly
    unrotated_poly = rotate(poly, -orig_angle)

    # figure out the factors to expand by on the x and y axis
    min_x, min_y, max_x, max_y = unrotated_poly.bounds
    width = max_x - min_x
    height = max_y - min_y
    x_factor = (width + 2 * width_expansion) / width
    y_factor = (height + 2 * height_expansion) / height

    # expand leftwards and rightwards
    expanded_poly = scale(unrotated_poly, xfact=x_factor, yfact=y_factor)

    # rerotate poly
    rerotated_poly = rotate(expanded_poly, orig_angle)

    return rerotated_poly

def min_rectangle_from_polygon(poly: Polygon) -> Polygon:
    min_x, min_y, max_x, max_y = poly.bounds
    return Polygon([
        (min_x, min_y),  # upper left
        (max_x, min_y),  # upper right
        (max_x, max_y),  # lower right
        (min_x, max_y),  # lower left
    ])

"""
Get the rotation of an obb box
"""
def get_obb_rotation(obb_points: numpy.ndarray) -> float:
    # compute center
    center = numpy.mean(obb_points, axis=0)

    # center the points
    centered = obb_points - center

    # compute covariance matrix
    cov = numpy.cov(centered.T)

    # eigen decomposition
    eigenvalues, eigenvectors = numpy.linalg.eig(cov)

    # principal component (largest eigenvalue)
    main_vec = eigenvectors[:, numpy.argmax(eigenvalues)]

    # --- enforce deterministic direction ---
    # make x component non-negative
    if main_vec[0] < 0: main_vec = -main_vec

    angle = math.degrees(math.atan2(main_vec[1], main_vec[0]))

    # add by 90 degrees and normalize to [0, 360)
    angle = (angle + 90) % 360.0

    return angle

"""
clean up a mask (can be obb or segmentation points) to remove anything that's
very crossed over one another
"""
def clean_up_points(points: numpy.ndarray, min_shape_overlap: float, min_intersection: float) -> numpy.ndarray:
    indexes_to_remove = set()

    # search first. anything that overlaps and intersects too much with an existing
    # one is to be removed
    points_length = len(points)
    for coords_one_index in range(points_length - 1):
        for coords_two_index in range(coords_one_index + 1, points_length):
            coords_one = points[coords_one_index]
            coords_two = points[coords_two_index]

            coords_overlap = shape_overlap_ratio(coords_one, coords_two)
            coords_intersection = intersection_ratio(coords_one, coords_two)

            if coords_overlap >= min_shape_overlap and coords_intersection >= min_intersection:
                indexes_to_remove.add(coords_two_index)

    if not indexes_to_remove: return points

    keep_mask = numpy.ones(points_length, dtype=bool)
    keep_mask[list(indexes_to_remove)] = False

    if isinstance(points, numpy.ndarray): return points[keep_mask]
    else: return [p for i, p in enumerate(points) if keep_mask[i]]

"""
IoU between two polygons given as Nx2 points.
"""
def shape_overlap_ratio(poly_a_xy: numpy.ndarray, poly_b_xy: numpy.ndarray) -> float:
    pa = to_valid_polygon(poly_a_xy)
    pb = to_valid_polygon(poly_b_xy)
    if pa is None or pb is None: return 0.0

    inter_area = pa.intersection(pb).area
    union_area = pa.area + pb.area - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0

"""
Coverage of two polygons given as Nx2 points.
"""
def intersection_ratio(poly_a_xy: numpy.ndarray, poly_b_xy: numpy.ndarray) -> float:
    pa = to_valid_polygon(poly_a_xy)
    pb = to_valid_polygon(poly_b_xy)
    if pa is None or pb is None: return 0.0

    inter_area = pa.intersection(pb).area
    return float(inter_area / pa.area) if pa.area > 0 else 0.0

def line_in_shape_overlap_ratio(line_coords: numpy.ndarray, poly_coords: numpy.ndarray) -> float:
    line = to_valid_line(line_coords)
    poly = to_valid_polygon(poly_coords)
    if line is None or poly_coords is None: return 0.0

    inter_length = line.intersection(poly).length
    union_value = line.length + poly.area - inter_length
    return float(inter_length / union_value) if union_value > 0 else 0.0

def line_in_shape_intersection_ratio(line_coords: numpy.ndarray, poly_coords: numpy.ndarray) -> float:
    line = to_valid_line(line_coords)
    poly = to_valid_polygon(poly_coords)
    if line is None or poly_coords is None: return 0.0

    inter_length = line.intersection(poly).length
    return float(inter_length / line.length) if line.length > 0 else 0.0

def extend_line(line: LineString, extension: float) -> LineString:
    (x1, y1), (x2, y2) = list(line.coords)

    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)

    if length == 0: return line  # cannot extend a point

    ux = dx / length
    uy = dy / length

    # extend both ends
    new_start = (x1 - ux * extension, y1 - uy * extension)
    new_end   = (x2 + ux * extension, y2 + uy * extension)

    return LineString([new_start, new_end])

def has_alphanumeric_chars(string: str) -> bool:
    return any(char.isalnum() for char in string)