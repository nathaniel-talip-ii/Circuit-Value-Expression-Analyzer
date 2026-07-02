import os

SETTINGS = None

_SETTINGS_FILE = "settings.txt"

class Settings:
    def __init__(self):
        self._settings_dic: dict[str, dict[str, SettingsValue]] = {}
        self._setting_options: dict[tuple[str, str], list[str]] = {}

    def set_setting(self, category: str, name: str, init_value: str | float | int | None = "", description: str | None = ""):
        if category not in self._settings_dic:
            self._settings_dic[category] = {}
        self._settings_dic[category][name] = SettingsValue(init_value, description)

    def update_setting(self, category: str, name: str, value: str | float | int | None):
        self._settings_dic[category][name].set_value(value)

    def get_setting(self, category: str, name: str) -> str | float | int | None:
        return self._settings_dic[category][name].get_value()

    def get_setting_description(self, category: str, name: str) -> str:
        return self._settings_dic[category][name].get_description()

    def set_setting_options(self, category: str, name: str, options: list[str]):
        self._setting_options[(category, name)] = options

    def get_setting_options(self, category: str, name: str) -> list[str] | None:
        return self._setting_options.get((category, name))

    def get_categories(self) -> list[str]:
        return list(self._settings_dic.keys())

    def get_setting_names(self, category: str) -> list[str]:
        return list(self._settings_dic[category].keys())

    def has_setting(self, category: str, name: str) -> bool:
        return category in self._settings_dic and name in self._settings_dic[category]

    def save_to_txt(self):
        with open(_SETTINGS_FILE, "w", encoding="utf-8") as file:
            for category, settings_in_category in self._settings_dic.items():
                file.write(f"[{category}]\n")
                for name, setting_value in settings_in_category.items():
                    value = setting_value.get_value()
                    if value is None:
                        value = ""
                    file.write(f"{name}={value}\n")
                file.write("\n")

    def load_values_from_txt(self):
        if not os.path.exists(_SETTINGS_FILE): return

        current_category = None

        with open(_SETTINGS_FILE, "r", encoding="utf-8") as file:
            for raw_line in file:
                line = raw_line.strip()

                if not line:
                    continue

                if line.startswith("[") and line.endswith("]"):
                    current_category = line[1:-1]
                    continue

                if "=" not in line or current_category is None:
                    continue

                name, raw_value = line.split("=", 1)
                name = name.strip()
                raw_value = raw_value.strip()

                if not self.has_setting(current_category, name):
                    continue

                default_value = self.get_setting(current_category, name)
                parsed_value = parse_setting_value(raw_value, default_value)
                setting_options = self.get_setting_options(current_category, name)
                if setting_options is not None:
                    for option in setting_options:
                        if option.lower() == str(parsed_value).lower():
                            parsed_value = option
                            break
                self.update_setting(current_category, name, parsed_value)

class SettingsValue:
    def __init__(self, init_value: str | float | int | None = "", description: str | None = ""):
        self._value = init_value
        self._description = description

    def set_value(self, value: str | float | int | None): self._value = value

    def get_value(self) -> float | str | None:
        return self._value

    def get_description(self) -> str:
        return self._description

def parse_setting_value(raw_value: str, default_value: str | float | int | None) -> str | float | int | None:
    if default_value is None:
        return raw_value if raw_value != "" else None

    if isinstance(default_value, float):
        try:
            return float(raw_value)
        except ValueError:
            return default_value

    if isinstance(default_value, int):
        try:
            return int(raw_value)
        except ValueError:
            return default_value

    return raw_value

# create the settings specific to the program in just one method
def create_program_settings():
    global SETTINGS

    SETTINGS = Settings()

    # -----llm stuff -----
    SETTINGS.set_setting(
        "LLM-specific", "api_key", "",
        "The API key for the LLM you will use."
    )
    SETTINGS.set_setting(
        "LLM-specific", "model", "",
        "The name of the model for the LLM you will use."
    )
    SETTINGS.set_setting(
        "LLM-specific", "url", "",
        "The url to the model you will use."
    )

    # -----model stuff-----
    SETTINGS.set_setting(
        "Model-Specific", "model", "YOLO8",
        "Select which YOLO model family to use."
    )
    SETTINGS.set_setting_options("Model-Specific", "model", ["YOLO8", "YOLO11"])

    # -----program constants-----
    # ---raw text detection---
    SETTINGS.set_setting(
        "Raw Text Detection", "OCR_SCALE_FACTOR", 5,
        "The factor in which images are to be scaled by in order to increase ocr accuracy."
    )
    SETTINGS.set_setting(
        "Raw Text Detection", "BOUNDING_BOX_WIDTH_EXPANSION_FOR_TEXT", 100,
        "The distance in pixels to expand the width of the bounding box of a component or value marker by when looking for text."
    )
    SETTINGS.set_setting(
        "Raw Text Detection", "BOUNDING_BOX_HEIGHT_EXPANSION_FOR_TEXT", 45,
        "The distance in pixels to expand the height of the bounding box of a component or value marker by when looking for text."
    )
    SETTINGS.set_setting(
        "Raw Text Detection", "COMPONENT_TEXT_POINTS_MIN_INTERSECTION", 0.3,
        "Min intersection ratio between two text points during raw detection before removal."
    )
    SETTINGS.set_setting(
        "Raw Text Detection", "COMPONENT_AND_TEXT_POINT_MIN_INTERSECTION", 0.7,
        "Min intersection ratio between text point and parent component during raw detection before removal."
    )
    # ---raw component detection---
    SETTINGS.set_setting(
        "Raw Component Detection", "COMPONENT_OBB_SEG_MIN_SHAPE_OVERLAP", 0.8,
        "Minimum shape overlap ratio between obb and segmentation result during raw detection to be considered a component."
    )
    SETTINGS.set_setting(
        "Raw Component Detection", "COMPONENT_OBB_SEG_MIN_INTERSECTION", 0.8,
        "Minimum intersection ratio between obb and segmentation result during raw detection to be considered a component."
    )
    SETTINGS.set_setting(
        "Raw Component Detection", "COMPONENT_MIN_SHAPE_OVERLAP", 0.1,
        "Min overlap ratio between two sets of points during raw detection to be considered the same."
    )
    SETTINGS.set_setting(
        "Raw Component Detection", "COMPONENT_MIN_INTERSECTION", 0.1,
        "Min intersection ratio between two sets of points during raw detection to be considered the same."
    )
    # ---raw value marker detection---
    SETTINGS.set_setting(
        "Raw Value Marker Detection", "VAL_MARKER_COORD_MIN_SHAPE_OVERLAP", 0.6,
        "Min overlap ratio between two sets of points during raw detection to be considered the same."
    )
    SETTINGS.set_setting(
        "Raw Value Marker Detection", "VAL_MARKER_COORD_MIN_INTERSECTION", 0.6,
        "min intersection ratio between two sets of points during raw detection to be considered the same."
    )
    SETTINGS.set_setting(
        "Raw Value Marker Detection", "VAL_MARKER_BOUNDING_BOX_WIDTH_EXPANSION", 30,
        "Is in pixels, is to be used to search for finding nearest text. This uses the obb of the detected component."
    )
    # ---line detection---
    SETTINGS.set_setting(
        "Line Detection", "LINE_COMPONENT_MIN_INTERSECTION", 0.9,
        "Minimum intersection between a line and a component. It must be extremely high to ensure that lines passing through do not count."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_COMPONENT_TEXT_POINT_MIN_INTERSECTION", 0.1,
        "Minimum intersection between a line and a text point for either component or value marker. It must be extremely low as there should be no lines in such places."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_VALUE_MARKER_MIN_INTERSECTION", 0.9,
        "Minimum intersection between a line and a value marker. It must be extremely high as there should be no lines in such places."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_MIN_PROXIMITY", 5,
        "How close a line must be to another line in pixels to be considered adjacent."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_MIN_ADJACENCY", 0.9,
        "Minimum adjacency ratio between two lines before combining them."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_ADJACENCY_CHECK_STEP_COUNT", 10,
        "The amount of steps along the line to take when checking for line adjacency before combining them."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_ROTATION_CHECK_TOLERANCE", 15,
        "Tolerance in degrees between two lines to compare when checking by how much they intersected with a component before combining them."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_LENGTH_EXTENSION_FOR_CORNER_SNAPPING", 15,
        "Extension in pixels to both ends of the line when checking for corners to snap to."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_WIDTH_EXTENSION_FOR_CORNER_SNAPPING", 15,
        "Extension in pixels to widen the line by when checking for corners to snap to."
    )
    SETTINGS.set_setting(
        "Line Detection", "LINE_CORNER_SNAPPING_CHECK_STEP_COUNT", 20,
        "The amount of steps along the line to take when checking for corners to snap to."
    )
    SETTINGS.set_setting(
        "Line Detection", "COMPONENT_SCALING_FOR_LINE_CROSS_DETECTION", 4,
        "The scale in which the bounds of a component is to be expanded by in order to detect lines that are within its bounds to then unite them."
    )
    # ---corner detection---
    SETTINGS.set_setting(
        "Corner Detection", "CORNER_QUALITY_LEVEL", 0.2,
        "Quality level of the image for finding corners in."
    )
    SETTINGS.set_setting(
        "Corner Detection", "CORNER_COMBINATION_MIN_DISTANCE", 25,
        "Due to how corner detection sometimes work, multiple corners that are close to each other will be combined based on their midpoint. This defines the minimum distance in pixels between two corners to then combine."
    )
    SETTINGS.set_setting(
        "Corner Detection", "COMPONENT_SCALING_FOR_CORNER_REMOVAL", 1.125,
        "The scale in which the bounds of a component is to be expanded by in order to remove corners that are too close to it."
    )
    # ---mesh creation---
    SETTINGS.set_setting(
        "Mesh Creation", "MESH_NODE_MERGE_TOLERANCE", 8,
        "Maximum distance (in pixels) within which two points are considered the same node. Used when merging detected corners, line endpoints, and component terminals into a single graph node. Helps compensate for small detection inaccuracies from OpenCV."
    )
    SETTINGS.set_setting(
        "Mesh Creation", "MESH_POINT_ON_LINE_TOLERANCE", 6,
        "Maximum perpendicular distance (in pixels) a point can have from a line segment and still be considered as lying on that line used when determining which nodes belong to a line so it can be split into smaller segments."
    )
    SETTINGS.set_setting(
        "Mesh Creation", "MESH_TERMINAL_SNAP_TOLERANCE", 12,
        "Maximum distance (in pixels) allowed when snapping a component terminal point to the nearest graph node if the terminal is farther than this, it will not connect to the graph, which may cause missing component edges."
    )
    SETTINGS.set_setting(
        "Mesh Creation", "MESH_MIN_AREA", 25,
        "Minimum polygon area required for a detected face to be considered a valid mesh used to filter out tiny or degenerate loops caused by noise or detection errors. Prevents false meshes from being created."
    )
    SETTINGS.set_setting(
        "Mesh Creation", "MESH_VALUE_MARKER_COMPONENT_TOLERANCE", 20,
        "Maximum pixel distance allowed between a value marker and its nearest component to be considered to belong to that component."
    )
    # ---drawing settings---
    SETTINGS.set_setting(
        "Drawing Settings", "LINE_THICKNESS", 1,
        "Thickness of lines when drawing connections."
    )
    SETTINGS.set_setting(
        "Drawing Settings", "CORNER_RADIUS", 2,
        "Radius of points when drawing corners."
    )

    # -----create the txt with defaults if it doesnt exist-----
    if os.path.exists(_SETTINGS_FILE): SETTINGS.load_values_from_txt()
    else: SETTINGS.save_to_txt()
