from detection.raw_detection import (
    detect_raw_component_info,
    detect_raw_text,
    detect_raw_value_marker_info,
)
from detection.component import components, value_holder, units, value_markers

import detection.utils as utils
import re, numpy, math

_NUMBER_PATTERN = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
_PREFIX_CHARS = "kMGmun"
_UNIT_CHARS = "AVSHFW"

# strict, known unit parse
_UNIT_VALUE_PATTERN = re.compile(
    rf'^\s*({_NUMBER_PATTERN})\s*([{_PREFIX_CHARS}]?)\s*([{_UNIT_CHARS}])\s*$'
)

# number + arbitrary tail
_NUMERIC_TAIL_PATTERN = re.compile(
    rf'^\s*({_NUMBER_PATTERN})(?:\s*([a-zA-Z][a-zA-Z0-9]*))?\s*$'
)

# pure variable only
_VARIABLE_ONLY_PATTERN = re.compile(
    r'^\s*([a-zA-Z][a-zA-Z0-9]*)\s*$'
)

# number only
_NUMBER_PATTERN = r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
_NUMBER_REGEX = re.compile(_NUMBER_PATTERN)

# cacheing purposes: for storing counts
component_and_count = {}

"""
returns a list of Component objects defined by the ComponentMatchResult class
"""
def get_components(
        match_results: list[detect_raw_component_info.ComponentMatchResult]
) -> list[components.Component]:
    to_return = []

    # segmentation results will be used for determining the component
    for match in match_results:
        # get component type
        component_type = match["component_type"]
        if component_type is None: continue

        # get component segmentation points, they are the main indicators of
        # component location
        component_points = match["seg_points"]
        if component_points is None: continue

        component_obbs = match["obb_points"]
        if component_obbs is None: continue

        # get raw detected text
        component_value_raw = match["raw_detected_text"]
        if component_value_raw is None: continue

        # get closest raw value
        closest_raw_value = _determine_closest_value_to_component(component_obbs, component_value_raw)
        if closest_raw_value is None: continue
        component_value = _get_object_type_value_from_string(closest_raw_value["text"], component_type)
        component_value_obbs = closest_raw_value["text_points"]

        # get component rotation
        rotation = match["obb_rotation"]

        # generate a name for the component
        component_short_name = components.get_component_type_short_name(component_type)
        if f"{component_short_name}" in component_and_count:
            count = component_and_count[f"{component_short_name}"]
            count += 1
            component_and_count[f"{component_short_name}"] = count
        else: component_and_count[f"{component_short_name}"] = 1

        component_name = component_short_name+str(component_and_count[f"{component_short_name}"])

        # create a new component
        to_return.append(components.Component(
            component_type=component_type,
            name=component_name,
            component_value=component_value,
            coord_list=component_points,
            box_corners=component_obbs,
            value_box_corners = component_value_obbs,
            angle=rotation
        ))

    return to_return

"""
returns a list of ValueMarker objects defined by the ValueMarkerMatchResult class
"""
def get_value_markers(
        raw_value_markers : list[detect_raw_value_marker_info.ValueMarkerMatchResult]
) -> list[value_markers.ValueMarker]:
    to_return = []

    for raw_value_marker in raw_value_markers:
        value_marker_type = raw_value_marker["value_marker_type"]
        if value_marker_type is None: continue

        # get value marker segmentation points, they are the main indicators of
        # value marker location
        value_marker_points = raw_value_marker["obb_points"]
        if value_marker_points is None: continue

        # get rotation
        value_marker_rotation = raw_value_marker["obb_rotation"]
        if value_marker_rotation is None: continue

        # get raw detected text
        value_marker_value_raw = raw_value_marker["raw_detected_text"]
        if value_marker_value_raw is None: continue

        # get closest raw value
        closest_raw_value = _determine_closest_value_to_component(value_marker_points, value_marker_value_raw)
        if closest_raw_value is None: continue
        value_marker_value = _get_object_type_value_from_string(closest_raw_value["text"], value_marker_type)
        value_marker_value_points = closest_raw_value["text_points"]

        to_return.append(value_markers.ValueMarker(
            value_marker_type=value_marker_type,
            box_corners = value_marker_points,
            value=value_marker_value,
            value_corners=value_marker_value_points,
            angle=value_marker_rotation
        ))

    return to_return

"""
This is for determining the closest numerical value to a component or a value marker
"""
def _determine_closest_value_to_component(
        component_obbs : numpy.ndarray,
        raw_text_values : list[detect_raw_text.TextMatchResult]
) -> detect_raw_text.TextMatchResult | None:
    component_obb_center = utils.to_valid_polygon(component_obbs).centroid

    closest_text_point_polygon = None
    closest_text_point_index = -1
    for raw_text_value_index, raw_text_value in enumerate(raw_text_values):
        raw_text_value_pos_poly = utils.to_valid_polygon(raw_text_value["text_points"])

        # if there's no closest polygon yet, just get the first one encountered
        if closest_text_point_polygon is None:
            closest_text_point_polygon = raw_text_value_pos_poly
            closest_text_point_index = raw_text_value_index
        else:
            # get distance between centers of component_obb_center and raw_text_value_pos_poly
            distance_raw_text_poly_x = component_obb_center.x - raw_text_value_pos_poly.centroid.x
            distance_raw_text_poly_y = component_obb_center.y - raw_text_value_pos_poly.centroid.y
            distance_raw_text_poly = math.sqrt(distance_raw_text_poly_x ** 2 + distance_raw_text_poly_y ** 2)

            # get distance between centers of component_obb_center and closest_text_point_polygon
            distance_current_closest_x = component_obb_center.x - closest_text_point_polygon.centroid.x
            distance_current_closest_y = component_obb_center.y - closest_text_point_polygon.centroid.y
            distance_current_closest = math.sqrt(distance_current_closest_x ** 2 + distance_current_closest_y ** 2)

            # test by distance
            if distance_raw_text_poly < distance_current_closest:
                closest_text_point_polygon = raw_text_value_pos_poly
                closest_text_point_index = raw_text_value_index

    # get final closest text result
    if closest_text_point_index < 0: return None
    return raw_text_values[closest_text_point_index]

def _get_object_type_value_from_string(
        string_value: str,
        object_type: components.ComponentType | value_markers.ValueMarkerType
) -> value_holder.ValueHolder | None:
    # -----define fallback value and validate object_type-----
    # find default unit and fallback value using component
    if isinstance(object_type, components.ComponentType):
        default_unit = components.default_unit_for_component(object_type)
        fallback_value = value_holder.ValueHolder(default_unit)
    elif isinstance(object_type, value_markers.ValueMarkerType):
        default_unit = value_markers.default_unit_for_value_marker(object_type)
        fallback_value = value_holder.ValueHolder(default_unit)
    else: raise Exception(f"Value {object_type} for object_type is not valid")

    # -----text checks and cleanup-----
    # if string is empty for some reason, return fallback value
    if len(string_value) == 0: return fallback_value

    # if there's no alphanumeric values for some reason, return fallback value
    alnum_test = utils.has_alphanumeric_chars(string_value)
    if not alnum_test: return fallback_value

    # clean up string value to remove all characters that are not alphanumeric nor decimal points nor negative signs
    string_value = re.sub(r'[^a-zA-Z0-9.\- ]', '', string_value)

    # -----prepare text for conversion-----
    # ---test if there's numbers immediately followed by a char, and add a space afterwards when there's such---
    numerical_str, variable_str, unit_str = _convert_string_for_analysis(string_value, object_type)

    # get values from strings
    numerical_value = float(numerical_str) if (numerical_str is not None and len(numerical_str) > 0) else 1.0
    unit_value, unit_prefix_value = units.get_unit_and_prefix_from_string(unit_str, object_type)

    # final return value
    return value_holder.ValueHolder(
        unit=unit_value,
        numerical_value=numerical_value,
        unit_prefix=unit_prefix_value,
        variable=variable_str
    )

"""
Get the string value and turn it into three different strings:
the numerical part, the variable part, and the unit part
and return them
"""
def _convert_string_for_analysis(
        string_value: str,
        object_type: components.ComponentType | value_markers.ValueMarkerType
) -> tuple[str | None, str | None, str | None]:
    string_value = string_value.strip()
    if not string_value: return None, None, None

    # cleanup string by removing extra numbers and make sure only the leftmost number remains
    match = _NUMBER_REGEX.search(string_value)
    if match is not None:
        numeric_str = match.group(0)
        tail_str = string_value[match.end():]
        tail_str = re.sub(r'(?<![a-zA-Z])([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?![a-zA-Z])', '', tail_str)

        # collapse whitespace
        normalized = f"{numeric_str} {tail_str}".strip()
        string_value = re.sub(r'\s+', ' ', normalized)

    # -----parsing all up ahead----
    # 1) strict parse for known units first
    match = _UNIT_VALUE_PATTERN.fullmatch(string_value)
    if match is not None:
        numeric_str, prefix_str, unit_char = match.groups()
        return numeric_str, None, (prefix_str or "") + unit_char

    # 2) parse number + tail
    match = _NUMERIC_TAIL_PATTERN.fullmatch(string_value)
    if match is not None:
        numeric_str, tail_str = match.groups()

        # numeric only
        if tail_str is None or len(tail_str) == 0:
            # for resistors, bare numeric text can reasonably default to ohms
            if _object_type_is_resistor(object_type): return numeric_str, None, "Ω"
            return numeric_str, None, None

        # resistor-specific OCR recovery for ohms
        if _object_type_is_resistor(object_type):
            # preserve definite Siemens readings only
            if tail_str == "S":
                return numeric_str, None, "S"

            if len(tail_str) >= 2 and units.get_prefix_from_char(tail_str[0]) is not None and tail_str[1] == "S":
                return numeric_str, None, tail_str[0] + "S"

            # otherwise assume the tail is an OCR-corrupted ohm symbol
            # if first char is a valid prefix, preserve it
            prefix_char = tail_str[0] if units.get_prefix_from_char(tail_str[0]) is not None else ""
            return numeric_str, None, prefix_char + "Ω"

        # non-resistor: treat as variable
        return numeric_str, tail_str, None

    # 3) variable only
    match = _VARIABLE_ONLY_PATTERN.fullmatch(string_value)
    if match is not None: return None, match.group(1), None

    return None, None, None


def _object_type_is_resistor(
        object_type: components.ComponentType | value_markers.ValueMarkerType
) -> bool:
    return (
            isinstance(object_type, components.ComponentType)
            and object_type.index == components.ComponentType.RESISTOR.index
    )

def _first_char_is_alphanumeric(string: str) -> bool:
    return utils.has_alphanumeric_chars(string[0])

def _first_char_is_numeric(string: str) -> bool:
    return string[0].isdigit()