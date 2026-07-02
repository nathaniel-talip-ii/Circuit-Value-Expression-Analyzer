"""
This file contains classes pertaining to information involving components
"""

import numpy
from enum import Enum
from . import value_holder, units

"""
This enum is for the component type to hold. Color to be assigned to them for visual purposes
is in a tuple in bgr
"""
class ComponentType(Enum):
    BATTERY = (0, 158, 163, 255)
    CAPACITOR_POLARIZED = (1, 13, 56, 212)
    DEPENDENT_CURRENT_SOURCE = (2, 105, 192, 255)
    DEPENDENT_VOLTAGE_SOURCE = (3, 0, 139, 173)
    INDEPENDENT_CURRENT_SOURCE = (4, 97, 242, 211)
    INDEPENDENT_VOLTAGE_SOURCE = (5, 13, 158, 56)
    INDUCTOR = (6, 211, 219, 92)
    RESISTOR = (7, 217, 109, 9)

    def __init__(self, index : int, b: int, g: int, r: int):
        self.index = index
        self.color = (b, g, r)

"""
This is a representation of a component that has been detected in the image

component_type: the component type
component_value: the value associated with the component
coord_list: an array full of tuples that represent the xy coords of each point that creates the shape of the component
angle: the angle in degrees of the component
"""
class Component:
    def __init__(
            self,
            component_type: ComponentType,
            name: str | None = "",
            component_value: value_holder.ValueHolder | None = value_holder.ValueHolder(units.Unit.OHMS),
            coord_list: list[numpy.ndarray] | None = numpy.array([]),
            box_corners: numpy.ndarray | None = numpy.array([]),
            value_box_corners: numpy.ndarray | None = numpy.array([]),
            angle: float | None = 0
    ):
        self.component_type = component_type
        self.name = name
        self.component_value = component_value
        self.coord_list = coord_list
        self.box_corners = box_corners
        self.value_box_corners = value_box_corners
        self.angle = angle

    def __str__(self):
        return f"Name={self.name}, Component={self.component_type}, Value={self.component_value}, Orientation={self.angle}°"

"""
This returns a ComponentType based on a given class name
"""
def get_component_type(class_name: str) -> ComponentType | None:
    match class_name:
        case "battery": return ComponentType.BATTERY
        case "capacitor_polarized": return ComponentType.CAPACITOR_POLARIZED
        case "dependent_current": return ComponentType.DEPENDENT_CURRENT_SOURCE
        case "dependent_voltage": return ComponentType.DEPENDENT_VOLTAGE_SOURCE
        case "independent_current": return ComponentType.INDEPENDENT_CURRENT_SOURCE
        case "independent_voltage": return ComponentType.INDEPENDENT_VOLTAGE_SOURCE
        case "inductor": return ComponentType.INDUCTOR
        case "resistor": return ComponentType.RESISTOR
    return None

def get_component_type_short_name(component_type: ComponentType) -> str:
    if component_type.index == ComponentType.BATTERY.index: return "V"
    elif component_type.index == ComponentType.INDEPENDENT_VOLTAGE_SOURCE.index: return "V"
    elif component_type.index == ComponentType.DEPENDENT_VOLTAGE_SOURCE.index: return "Vd"
    elif component_type.index == ComponentType.INDEPENDENT_CURRENT_SOURCE.index: return "I"
    elif component_type.index == ComponentType.DEPENDENT_CURRENT_SOURCE.index: return "Id"
    elif component_type.index == ComponentType.RESISTOR.index: return "R"
    elif component_type.index == ComponentType.INDUCTOR.index: return "L"
    elif component_type.index == ComponentType.CAPACITOR_POLARIZED.index: return "C"
    return ""

def default_unit_for_component(component_type: ComponentType) -> units.Unit | None:
    if component_type.index == ComponentType.BATTERY.index: return units.Unit.VOLTS
    elif component_type.index == ComponentType.INDEPENDENT_VOLTAGE_SOURCE.index: return units.Unit.VOLTS
    elif component_type.index == ComponentType.DEPENDENT_VOLTAGE_SOURCE.index: return units.Unit.VOLTS
    elif component_type.index == ComponentType.INDEPENDENT_CURRENT_SOURCE.index: return units.Unit.AMPERES
    elif component_type.index == ComponentType.DEPENDENT_CURRENT_SOURCE.index: return units.Unit.AMPERES
    elif component_type.index == ComponentType.RESISTOR.index: return units.Unit.OHMS
    elif component_type.index == ComponentType.CAPACITOR_POLARIZED.index: return units.Unit.FARADS
    elif component_type.index == ComponentType.INDUCTOR.index: return units.Unit.HENRIES
    return None


