from detection.component import components, value_markers
import numpy

class Mesh:
    def __init__(
            self,
            coord_list: numpy.ndarray,
            component_list: list[components.Component]
    ):
        self.coord_list = coord_list
        self.component_list = component_list
        self.value_marker_list = []

    def add_value_marker(self, value_marker: value_markers.ValueMarker):
        self.value_marker_list.append(value_marker)

    def __str__(self):
        component_string_list = "\n  ".join(str(c) for c in self.component_list) or "None"
        value_marker_list = "\n  ".join(str(c) for c in self.value_marker_list) or "None"
        return (
            f"  Components:\n  {component_string_list}\n"
            f"  Value Markers:\n  {value_marker_list}\n"
        )