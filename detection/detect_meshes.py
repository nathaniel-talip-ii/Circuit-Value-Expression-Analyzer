import detection.utils as utils
import detection.raw_result_processing as raw_result_processing
from detection.circuit_frame import detect_corners, detect_lines, correct_corners_and_lines, mesh
from detection.raw_detection import detect_raw_component_info, detect_raw_value_marker_info, raw_component_info_cleanup
import detection.component.components as components
import detection.component.value_markers as value_markers
import ui.settings as settings
import numpy, math, collections, shapely

# ---------- graph structures ----------
class _GraphNode:
    def __init__(self, index: int, point: numpy.ndarray):
        self.index = index
        self.point = numpy.asarray(point, dtype=float)

class _GraphEdge:
    def __init__(
            self,
            node_a: int,
            node_b: int,
            kind: str,
            obj=None
    ):
        self.node_a = node_a
        self.node_b = node_b
        self.kind = kind          # "wire" or "component"
        self.obj = obj            # original line/component object


# ---------- geometry helpers ----------
def _distance(a: numpy.ndarray, b: numpy.ndarray) -> float:
    return float(numpy.linalg.norm(numpy.asarray(a, dtype=float) - numpy.asarray(b, dtype=float)))


def _polygon_signed_area(points: list[numpy.ndarray]) -> float:
    if len(points) < 3: return 0.0

    area = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1

    return area / 2.0


def _projection_t(point: numpy.ndarray, line_a: numpy.ndarray, line_b: numpy.ndarray) -> float:
    ab = line_b - line_a
    ab_len_sq = float(numpy.dot(ab, ab))
    if ab_len_sq == 0.0: return 0.0

    return float(numpy.dot(point - line_a, ab) / ab_len_sq)


def _point_on_segment(
        point: numpy.ndarray,
        line_a: numpy.ndarray,
        line_b: numpy.ndarray
) -> bool:
    point = numpy.asarray(point, dtype=float)
    line_a = numpy.asarray(line_a, dtype=float)
    line_b = numpy.asarray(line_b, dtype=float)

    ab = line_b - line_a
    ab_len_sq = float(numpy.dot(ab, ab))

    if ab_len_sq == 0.0:
        return _distance(point, line_a) <= settings.SETTINGS.get_setting("Mesh Creation", "MESH_POINT_ON_LINE_TOLERANCE")

    t = float(numpy.dot(point - line_a, ab) / ab_len_sq)
    if t < 0.0 or t > 1.0: return False

    proj = line_a + t * ab
    return _distance(point, proj) <= settings.SETTINGS.get_setting("Mesh Creation", "MESH_POINT_ON_LINE_TOLERANCE")


def _extract_line_endpoints(line_points: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    if line_points is None:
        return None

    line_points = numpy.asarray(line_points, dtype=float)
    if line_points.shape != (2, 2):
        return None

    return line_points[0], line_points[1]


def _order_quad_points(points: numpy.ndarray) -> numpy.ndarray:
    points = numpy.asarray(points, dtype=float)
    if points.shape != (4, 2):
        return points

    center = numpy.mean(points, axis=0)

    def angle_from_center(p: numpy.ndarray) -> float:
        return math.atan2(float(p[1] - center[1]), float(p[0] - center[0]))

    ordered = sorted(points, key=angle_from_center)
    return numpy.asarray(ordered, dtype=float)


def _get_component_terminal_points(comp: components.Component) -> list[numpy.ndarray]:
    if comp.coord_list is None: return []

    corners = numpy.asarray(comp.coord_list, dtype=float)
    if corners.shape != (4, 2): return []

    corners = _order_quad_points(corners)
    p0, p1, p2, p3 = corners

    len01 = float(numpy.linalg.norm(p1 - p0))
    len12 = float(numpy.linalg.norm(p2 - p1))

    mid01 = (p0 + p1) / 2.0
    mid12 = (p1 + p2) / 2.0
    mid23 = (p2 + p3) / 2.0
    mid30 = (p3 + p0) / 2.0

    if len01 < len12: return [mid01, mid23]

    return [mid12, mid30]


def _merge_points(points: list[numpy.ndarray]) -> list[numpy.ndarray]:
    merged: list[numpy.ndarray] = []

    for point in points:
        point = numpy.asarray(point, dtype=float)

        matched_index = None
        for i, existing in enumerate(merged):
            if _distance(point, existing) <= settings.SETTINGS.get_setting("Mesh Creation", "MESH_NODE_MERGE_TOLERANCE"):
                matched_index = i
                break

        if matched_index is None: merged.append(point.copy())
        else: merged[matched_index] = (merged[matched_index] + point) / 2.0

    return merged


def _nearest_node_index(
        point: numpy.ndarray,
        nodes: list[_GraphNode]
) -> int | None:
    best_index = None
    best_distance = float("inf")

    for node in nodes:
        dist = _distance(point, node.point)
        if dist <= settings.SETTINGS.get_setting("Mesh Creation", "MESH_TERMINAL_SNAP_TOLERANCE") and dist < best_distance:
            best_distance = dist
            best_index = node.index

    return best_index


def _canonical_cycle(cycle: list[int]) -> tuple[int, ...]:
    if not cycle: return tuple()

    n = len(cycle)
    rotations = []

    for i in range(n): rotations.append(tuple(cycle[i:] + cycle[:i]))

    reversed_cycle = list(reversed(cycle))
    for i in range(n): rotations.append(tuple(reversed_cycle[i:] + reversed_cycle[:i]))

    return min(rotations)


# ---------- graph building ----------
def _create_nodes(
        component_list: list[components.Component],
        line_list: numpy.ndarray,
        corner_list: numpy.ndarray
) -> list[_GraphNode]:
    raw_points: list[numpy.ndarray] = []

    # corners
    for corner in corner_list:
        if corner is None: continue

        corner = numpy.asarray(corner, dtype=float)
        if corner.shape == (2,):
            raw_points.append(corner)

    # line endpoints
    for line in line_list:
        endpoints = _extract_line_endpoints(line)
        if endpoints is None: continue

        line_a, line_b = endpoints
        raw_points.append(line_a)
        raw_points.append(line_b)

    # component terminal points
    for comp in component_list:
        terminal_points = _get_component_terminal_points(comp)
        raw_points.extend(terminal_points)

    merged_points = _merge_points(raw_points)
    return [_GraphNode(i, point) for i, point in enumerate(merged_points)]


def _create_wire_edges(
        line_list: numpy.ndarray,
        nodes: list[_GraphNode]
) -> list[_GraphEdge]:
    edges: list[_GraphEdge] = []
    dedup: set[tuple[int, int, str]] = set()

    for line in line_list:
        endpoints = _extract_line_endpoints(line)
        if endpoints is None: continue

        line_a, line_b = endpoints

        node_hits: list[tuple[float, int]] = []
        for node in nodes:
            if _point_on_segment(node.point, line_a, line_b):
                t = _projection_t(node.point, line_a, line_b)
                node_hits.append((t, node.index))

        if len(node_hits) < 2: continue

        node_hits.sort(key=lambda item: item[0])

        filtered_hits: list[tuple[float, int]] = []
        seen_node_indexes = set()
        for t, node_index in node_hits:
            if node_index in seen_node_indexes:
                continue
            filtered_hits.append((t, node_index))
            seen_node_indexes.add(node_index)

        for i in range(len(filtered_hits) - 1):
            node_a = filtered_hits[i][1]
            node_b = filtered_hits[i + 1][1]

            if node_a == node_b: continue

            key = (min(node_a, node_b), max(node_a, node_b), "wire")
            if key in dedup: continue

            dedup.add(key)
            edges.append(_GraphEdge(node_a, node_b, "wire", obj=line))

    return edges


def _create_component_edges(
        component_list: list[components.Component],
        nodes: list[_GraphNode]
) -> list[_GraphEdge]:
    edges: list[_GraphEdge] = []
    dedup: set[tuple[int, int, int]] = set()

    for comp_index, comp in enumerate(component_list):
        terminal_points = _get_component_terminal_points(comp)
        if len(terminal_points) != 2:
            continue

        node_a = _nearest_node_index(terminal_points[0], nodes)
        node_b = _nearest_node_index(terminal_points[1], nodes)

        if node_a is None or node_b is None:
            continue

        if node_a == node_b:
            continue

        key = (min(node_a, node_b), max(node_a, node_b), comp_index)
        if key in dedup:
            continue

        dedup.add(key)
        edges.append(_GraphEdge(node_a, node_b, "component", obj=comp))

    return edges


# ---------- face finding ----------
def _build_sorted_neighbors(
        nodes: list[_GraphNode],
        edges: list[_GraphEdge]
) -> dict[int, list[int]]:
    neighbor_angles: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)

    for edge in edges:
        point_a = nodes[edge.node_a].point
        point_b = nodes[edge.node_b].point

        angle_ab = math.atan2(float(point_b[1] - point_a[1]), float(point_b[0] - point_a[0]))
        angle_ba = math.atan2(float(point_a[1] - point_b[1]), float(point_a[0] - point_b[0]))

        neighbor_angles[edge.node_a].append((edge.node_b, angle_ab))
        neighbor_angles[edge.node_b].append((edge.node_a, angle_ba))

    sorted_neighbors: dict[int, list[int]] = {}
    for node_index, values in neighbor_angles.items():
        values.sort(key=lambda item: item[1])
        sorted_neighbors[node_index] = [neighbor_index for neighbor_index, _ in values]

    return sorted_neighbors

"""
Walk all faces of the planar graph.
Returns node index cycles.
"""
def _walk_faces(
        nodes: list[_GraphNode],
        edges: list[_GraphEdge]
) -> list[list[int]]:
    sorted_neighbors = _build_sorted_neighbors(nodes, edges)
    visited_half_edges: set[tuple[int, int]] = set()
    faces: list[list[int]] = []

    for edge in edges:
        for start_u, start_v in ((edge.node_a, edge.node_b), (edge.node_b, edge.node_a)):
            if (start_u, start_v) in visited_half_edges:
                continue

            if start_u not in sorted_neighbors or start_v not in sorted_neighbors:
                continue

            face: list[int] = []
            u, v = start_u, start_v

            while True:
                if (u, v) in visited_half_edges: break

                visited_half_edges.add((u, v))
                face.append(u)

                ordered_neighbors = sorted_neighbors.get(v, [])
                if not ordered_neighbors:
                    break

                try: reverse_index = ordered_neighbors.index(u)
                except ValueError: break

                # choose previous neighbor in CCW order
                next_index = (reverse_index - 1) % len(ordered_neighbors)
                w = ordered_neighbors[next_index]

                u, v = v, w

                if (u, v) == (start_u, start_v): break

            if len(face) >= 3 and (u, v) == (start_u, start_v):
                faces.append(face)

    return faces

"""
Remove edges that cannot belong to any cycle by iteratively pruning
nodes of degree < 2. This removes dangling/open OCR artifacts such as
stray 'V' strokes inside an otherwise valid mesh.
"""
def _prune_non_cyclic_edges(
        nodes: list[_GraphNode],
        edges: list[_GraphEdge]
) -> list[_GraphEdge]:
    if not edges:
        return []

    remaining_edges = edges.copy()

    while True:
        degree_map: dict[int, int] = collections.defaultdict(int)
        for edge in remaining_edges:
            degree_map[edge.node_a] += 1
            degree_map[edge.node_b] += 1

        removable_nodes = {
            node_index for node_index, degree in degree_map.items()
            if degree < 2
        }

        if not removable_nodes:
            break

        new_remaining_edges = []
        for edge in remaining_edges:
            if edge.node_a in removable_nodes or edge.node_b in removable_nodes:
                continue
            new_remaining_edges.append(edge)

        if len(new_remaining_edges) == len(remaining_edges):
            break

        remaining_edges = new_remaining_edges

    return remaining_edges

def _filter_mesh_faces(
        nodes: list[_GraphNode],
        raw_faces: list[list[int]]
) -> list[list[int]]:
    unique_faces: dict[tuple[int, ...], list[int]] = {}

    for face in raw_faces:
        if len(set(face)) < 3:
            continue

        key = _canonical_cycle(face)
        unique_faces[key] = face

    faces = list(unique_faces.values())
    if not faces: return []

    valid_faces: list[list[int]] = []
    signed_areas: list[float] = []
    abs_areas: list[float] = []

    for face in faces:
        polygon_points = [nodes[node_index].point for node_index in face]
        signed_area = _polygon_signed_area(polygon_points)
        area = abs(signed_area)

        if area >= settings.SETTINGS.get_setting("Mesh Creation", "MESH_MIN_AREA"):
            valid_faces.append(face)
            signed_areas.append(signed_area)
            abs_areas.append(area)

    if not valid_faces: return []

    # If only one valid face exists, keep it.
    # Removing it as "outer face" would destroy real single-loop meshes.
    if len(valid_faces) == 1: return valid_faces

    # Try to remove the outer face as the largest valid face.
    # This is safer now because single-face cases are preserved.
    outer_face_index = max(range(len(valid_faces)), key=lambda i: abs_areas[i])

    result: list[list[int]] = []
    for i, face in enumerate(valid_faces):
        if i == outer_face_index:
            continue
        result.append(face)

    return result


# ---------- mesh association helpers ----------
def _find_edges_on_face(
        face: list[int],
        edges: list[_GraphEdge]
) -> list[_GraphEdge]:
    face_directed_edges = set()
    for i in range(len(face)):
        node_a = face[i]
        node_b = face[(i + 1) % len(face)]
        face_directed_edges.add((node_a, node_b))
        face_directed_edges.add((node_b, node_a))

    result = []
    for edge in edges:
        if (edge.node_a, edge.node_b) in face_directed_edges or (edge.node_b, edge.node_a) in face_directed_edges:
            result.append(edge)

    return result

def _find_components_in_face(
        face_points: list[numpy.ndarray],
        component_list: list[components.Component]
) -> list[components.Component]:
    if len(face_points) < 3: return []

    face_polygon = shapely.Polygon(face_points)
    if not face_polygon.is_valid or face_polygon.area <= 0: return []

    result = []

    for comp in component_list:
        if comp.coord_list is None:  continue

        comp_coords = numpy.asarray(comp.coord_list, dtype=float)
        if comp_coords.shape[0] < 3: continue

        try: comp_polygon = shapely.Polygon(comp_coords)
        except Exception: continue

        if not comp_polygon.is_valid:
            comp_polygon = comp_polygon.buffer(0)

        if not comp_polygon.is_valid or comp_polygon.area <= 0:
            continue

        # component is considered part of the mesh if it lies inside
        # or touches the boundary significantly
        if face_polygon.covers(comp_polygon.centroid) or face_polygon.intersects(comp_polygon):
            result.append(comp)

    return result

def _order_components_clockwise_in_face(
        face_points: list[numpy.ndarray],
        component_list: list[components.Component]
) -> list[components.Component]:
    if len(component_list) <= 1:
        return component_list.copy()

    face_center = numpy.mean(numpy.asarray(face_points, dtype=float), axis=0)

    decorated = []

    for comp in component_list:
        if comp.coord_list is None: continue

        comp_coords = numpy.asarray(comp.coord_list, dtype=float)
        if comp_coords.size == 0: continue

        comp_center = numpy.mean(comp_coords, axis=0)

        dx = float(comp_center[0] - face_center[0])
        dy = float(comp_center[1] - face_center[1])

        # clockwise angle starting from top
        angle = math.atan2(dx, -dy)
        if angle < 0:
            angle += 2 * math.pi

        distance = math.hypot(dx, dy)
        decorated.append((angle, distance, comp))

    decorated.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in decorated]

# -----value marker-----
def _get_value_marker_center(
        value_marker: value_markers.ValueMarker
) -> numpy.ndarray | None:
    if value_marker.box_corners is None: return None

    box_corners = numpy.asarray(value_marker.box_corners, dtype=float)
    if box_corners.size == 0: return None

    return numpy.mean(box_corners, axis=0)


def _assign_value_markers_to_components(
        component_list: list[components.Component],
        value_marker_list: list[value_markers.ValueMarker]
):
    for value_marker in value_marker_list:
        marker_center = _get_value_marker_center(value_marker)
        if marker_center is None: continue

        marker_point = shapely.Point(marker_center)

        best_component = None
        best_distance = float("inf")

        for comp in component_list:
            if comp.coord_list is None: continue

            comp_polygon = utils.to_valid_polygon(comp.coord_list)
            distance = comp_polygon.distance(marker_point)
            if distance < best_distance:
                best_distance = distance
                best_component = comp

        if (best_component is not None
                and best_distance <= settings.SETTINGS.get_setting("Mesh Creation", "MESH_VALUE_MARKER_COMPONENT_TOLERANCE")):
            value_marker.add_covered_component(best_component)


def _add_value_markers_to_meshes(
        mesh_list: list[mesh.Mesh],
        value_marker_list: list[value_markers.ValueMarker]
):
    for value_marker in value_marker_list:
        covered_components = value_marker.covered_components

        for current_mesh in mesh_list:
            if any(comp in current_mesh.component_list for comp in covered_components):
                current_mesh.add_value_marker(value_marker)

# ---------- main method ----------
def create_meshes(image_path: str) -> tuple[
    list[mesh.Mesh],
    list[components.Component],
    list[value_markers.ValueMarker],
    numpy.ndarray,
    numpy.ndarray
]:
    # -----mesh element creation phase-----
    # get raw component and value marker info
    raw_value_marker_info = detect_raw_value_marker_info.get_raw_value_holder_info(image_path)
    raw_component_info = detect_raw_component_info.get_raw_component_info(image_path)

    # get value marker info
    value_marker_list = raw_result_processing.get_value_markers(raw_value_marker_info)

    # clean up raw_component_info using raw_value_marker_info in order to remove
    # numerical values that may cross over into value holders
    raw_component_info = raw_component_info_cleanup.cleanup_raw_component_info(raw_component_info, value_marker_list)

    # get component info
    component_list = raw_result_processing.get_components(raw_component_info)

    # get corner info
    corner_list = detect_corners.get_corner_info(image_path, component_list, value_marker_list)

    # get line info
    line_list = detect_lines.get_line_info(image_path, component_list, value_marker_list)

    # perform line and corner correction
    # this basically means ensuring that the lines and corners follow the original
    # circuit as much as possible and also involves altering them
    line_list = correct_corners_and_lines.normalize(component_list, line_list, corner_list)

    # -----(debug) print components-----
    for component in component_list:
        print(component)

    for value_marker in value_marker_list:
        print(value_marker)

    # -----mesh creation phase-----
    # 1. Create graph nodes
    nodes = _create_nodes(
        component_list=component_list,
        line_list=line_list,
        corner_list=corner_list
    )

    # there should be at least 3 nodes for a mesh to exist
    if len(nodes) < 3: return [], component_list, value_marker_list, corner_list, line_list

    # 2. Create graph edges
    wire_edges = _create_wire_edges(
        line_list=line_list,
        nodes=nodes
    )

    component_edges = _create_component_edges(
        component_list=component_list,
        nodes=nodes
    )

    all_edges = wire_edges + component_edges
    if len(all_edges) < 3: return [], component_list, value_marker_list, corner_list, line_list

    all_edges = _prune_non_cyclic_edges(
        nodes=nodes,
        edges=all_edges
    )

    if len(all_edges) < 3: return [], component_list, value_marker_list, corner_list, line_list

    # 3. Walk graph faces
    raw_faces = _walk_faces(
        nodes=nodes,
        edges=all_edges
    )

    mesh_faces = _filter_mesh_faces(
        nodes=nodes,
        raw_faces=raw_faces
    )

    if not mesh_faces: return [], component_list, value_marker_list, corner_list, line_list

    # 4. Convert faces into mesh objects
    mesh_list: list[mesh.Mesh] = []

    for face in mesh_faces:
        face_points = [nodes[node_index].point for node_index in face]
        face_polygon = numpy.asarray(face_points, dtype=float)

        face_components = _find_components_in_face(
            face_points=face_points,
            component_list=component_list
        )

        face_components = _order_components_clockwise_in_face(
            face_points=face_points,
            component_list=face_components
        )

        new_mesh = mesh.Mesh(
            coord_list=face_polygon,
            component_list=face_components
        )

        mesh_list.append(new_mesh)

    # 5. Assign value markers to components
    _assign_value_markers_to_components(
        component_list=component_list,
        value_marker_list=value_marker_list
    )

    # 6. Propagate value markers into meshes
    _add_value_markers_to_meshes(
        mesh_list=mesh_list,
        value_marker_list=value_marker_list
    )

    return mesh_list, component_list, value_marker_list, corner_list, line_list