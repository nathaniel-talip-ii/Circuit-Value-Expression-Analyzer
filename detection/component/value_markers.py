from enum import Enum
from . import units
from . import value_holder
from . import components

import numpy

"""
A value marker is a marker that indicates a value in a specific area
"""
class ValueMarkerType(Enum):
    VOLTAGE = 0
    CURRENT = 1

class ValueMarker:
    def __init__(
            self,
            value_marker_type: ValueMarkerType,
            box_corners: numpy.ndarray | None = numpy.array([]),
            value: value_holder.ValueHolder | None = None,
            value_corners: numpy.ndarray | None = None,
            angle: float | None = 0
    ):
        self.value_marker_type = value_marker_type
        self.box_corners = box_corners
        self.angle = angle

        # set null value holder here
        if value is None:
            if value_marker_type == ValueMarkerType.VOLTAGE: self.value = value_holder.ValueHolder(units.Unit.VOLTS)
            elif value_marker_type == ValueMarkerType.CURRENT: self.value = value_holder.ValueHolder(units.Unit.AMPERES)
        else: self.value = value

        self.value_corners = value_corners

        self.covered_components: list[components.Component] = []
        self.covered_node_indexes: list[int] = []

    def add_covered_component(self, component: components.Component):
        self.covered_components.append(component)

    def add_covered_node_index(self, node_index: int):
        self.covered_node_indexes.append(node_index)

    def __str__(self):
        normal_string = f"Value Marker Type={self.value_marker_type}, Value={self.value}, Orientation={self.angle}°"
        covered_components_string = ", ".join(str(i) for i in self.covered_components)
        return (
            f"{normal_string}\n"
            "    Covered Components:\n"
            f"    {covered_components_string}\n"
        )

def get_value_marker_type(class_name: str) -> ValueMarkerType | None:
    match class_name:
        case "current_marker":
            return ValueMarkerType.CURRENT
        case "voltage_marker":
            return ValueMarkerType.VOLTAGE

    return None

def default_unit_for_value_marker(value_marker_type : ValueMarkerType) -> units.Unit | None:
    if value_marker_type.value == ValueMarkerType.VOLTAGE.value:
        return units.Unit.VOLTS
    elif value_marker_type.value == ValueMarkerType.CURRENT.value:
        return units.Unit.AMPERES
    return None