from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .components import ComponentType
    from .value_markers import ValueMarkerType

"""
This enum is for the units associated with a component or a marker
"""
class Unit(Enum):
    AMPERES = "A"
    VOLTS = "V"
    OHMS = "Ω"
    SIEMENS = "S"
    HENRIES = "H"
    FARADS = "F"
    WATTS = "W"

    def __init__(self, symbol : str):
        self.symbol = symbol

class UnitPrefix(Enum):
    KILO = "k"
    MEGA = "M"
    GIGA = "G"
    MILI = "m"
    MICRO = "u"
    NANO = "n"

    def __init__(self, symbol : str):
        self.symbol = symbol

"""
Returns the unit and unit prefix from a string which ideally represents
a unit + unit prefix
"""
def get_unit_and_prefix_from_string(
        string: str | None,
        object_type: ComponentType | ValueMarkerType
) -> tuple[Unit, UnitPrefix | None]:
    from .components import ComponentType as _ComponentType
    from .components import default_unit_for_component as _default_unit_for_component
    from .value_markers import ValueMarkerType as _ValueMarkerType
    from .value_markers import default_unit_for_value_marker as _default_unit_for_value_marker

    if isinstance(object_type, _ComponentType):
        fallback_unit = _default_unit_for_component(object_type)
    elif isinstance(object_type, _ValueMarkerType):
        fallback_unit = _default_unit_for_value_marker(object_type)
    else:
        raise Exception(f"Value {object_type} for object_type is not valid")

    if string is None:
        return fallback_unit, None

    # explicit ohm symbol support
    if string == "Ω":
        return Unit.OHMS, None

    if len(string) == 2 and string[1] == "Ω":
        return Unit.OHMS, get_prefix_from_char(string[0])

    # existing logic below...
    if 0 < len(string) <= 1:
        if not _char_corresponds_to_unit(string):
            return fallback_unit, None

        if isinstance(object_type, _ComponentType):
            if object_type.index == _ComponentType.RESISTOR.index and string != "S":
                unit = Unit.OHMS
            else:
                unit = _get_unit_from_char(string)
            return unit, None
        elif isinstance(object_type, _ValueMarkerType):
            return _get_unit_from_char(string), None

        return fallback_unit, None

    elif len(string) > 1:
        prefix = get_prefix_from_char(string[0])

        if isinstance(object_type, _ComponentType):
            if not _char_corresponds_to_unit(string):
                return fallback_unit, prefix

            if object_type.index == _ComponentType.RESISTOR.index and string[1] != "S":
                unit = Unit.OHMS
            else: unit = _get_unit_from_char(string[1])
            return unit, prefix
        elif isinstance(object_type, _ValueMarkerType):
            return _get_unit_from_char(string[1]), prefix

    return fallback_unit, None


def _char_corresponds_to_unit(string: str) -> bool:
    return string == "A" or string == "V" or string == "S" or string == "H" or string == "F" or string == "W"

"""
string is a 1 character long string
"""
def _get_unit_from_char(string: str) -> Unit | None:
    match string:
        case "A": return Unit.AMPERES
        case "V": return Unit.VOLTS
        case "S": return Unit.SIEMENS
        case "H": return Unit.HENRIES
        case "F": return Unit.FARADS
        case "W": return Unit.WATTS

    return None

"""
string is a 1 character long string
"""
def get_prefix_from_char(string: str) -> UnitPrefix | None:
    match string:
        case "k": return UnitPrefix.KILO
        case "M": return UnitPrefix.MEGA
        case "G": return UnitPrefix.GIGA
        case "m": return UnitPrefix.MILI
        case "u": return UnitPrefix.MICRO
        case "n": return UnitPrefix.NANO

    return None