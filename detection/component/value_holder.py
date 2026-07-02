from . import units

"""
This is to be placed in a component to make holding values easier
unit is the unit
numerical_value is the integer value in the form of a float
unit_prefix is the metric prefix (idk what they formally named) for the unit to use
variable is the attached variable in the form of a string
"""
class ValueHolder:
    def __init__(
            self,
            unit: units.Unit | None = units.Unit.OHMS,
            numerical_value: float | None = 0,
            unit_prefix: units.UnitPrefix | None = None,
            variable: str | None = None
    ):
        self.unit = unit
        self.numerical_value = numerical_value
        self.unit_prefix = unit_prefix
        self.variable = variable

    def __str__(self):
        if self.unit_prefix is None: unit_string = self.unit.symbol
        else: unit_string = self.unit_prefix.symbol + self.unit.symbol

        if self.variable is None:
            number_string = str(self.numerical_value)
            return f"{number_string} {unit_string}"
        else:
            number_string = str(self.numerical_value) if self.numerical_value != 1.0 else ""
            variable_string = str(self.variable) if self.variable else ""
            return f"{number_string}{variable_string}"