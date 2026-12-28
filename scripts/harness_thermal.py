"""Steady-state estimate for a rectangular straight-fin heat sink.

All lengths are metres, conductivity W/(m K), convection coefficient W/(m² K),
thermal resistances °C/W, temperatures °C and power W. The supplied coefficient
must represent the intended air flow; this model does not predict airflow.
The base is isothermal and only the upper base and fins exchange heat. Fin
ends and tips are included; the underside and edge of the base are excluded.
Fin efficiency uses the straight-fin corrected-length approximation with a
constant convection coefficient. Radiation assumes diffuse grey surfaces seeing
an isothermal ambient without mutual shielding; its area is uncorrected for fin
temperature gradients. Choking is a warning, not an airflow or penalty model.
This is an estimate, not a substitute for physical validation.
"""
from dataclasses import dataclass, fields
import math


@dataclass(frozen=True)
class FinArray:
    width_m: float
    length_m: float
    fin_height_m: float
    fin_thickness_m: float
    fin_count: int
    conductivity_w_mk: float
    convection_w_m2k: float
    emissivity: float
    ambient_c: float
    power_w: float
    junction_case_c_w: float
    case_sink_c_w: float
    min_boundary_gap_m: float
    max_junction_c: float


@dataclass(frozen=True)
class ThermalResult:
    gap_m: float
    exposed_area_m2: float
    fin_efficiency: float
    convective_w: float
    radiative_w: float
    resistance_c_w: float
    junction_c: float
    choked: bool
    overheated: bool


def evaluate(spec: FinArray) -> ThermalResult:
    """Return heat balance and warnings for the given physical inputs."""
    for field in fields(spec):
        value = getattr(spec, field.name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{field.name} must be finite')
    if not isinstance(spec.fin_count, int) or spec.fin_count < 2:
        raise ValueError('fin_count must be an integer of at least two')
    # The packed width and its subtraction can each round at the array scale.
    if (spec.width_m <= 0 or spec.length_m <= 0 or spec.fin_thickness_m <= 0
            or spec.fin_height_m < 0 or spec.conductivity_w_mk <= 0
            or spec.width_m - spec.fin_count * spec.fin_thickness_m
            <= 2 * math.ulp(spec.width_m)):
        raise ValueError('invalid fin dimensions or conductivity')
    if (spec.convection_w_m2k < 0 or not 0 <= spec.emissivity <= 1
            or (spec.convection_w_m2k == 0 and spec.emissivity == 0)
            or spec.ambient_c <= -273.15 or spec.power_w < 0
            or spec.junction_case_c_w < 0 or spec.case_sink_c_w < 0
            or spec.min_boundary_gap_m < 0 or spec.max_junction_c <= -273.15):
        raise ValueError('invalid thermal input')
    gap = (spec.width_m - spec.fin_count * spec.fin_thickness_m) / (spec.fin_count - 1)
    base = (spec.width_m - spec.fin_count * spec.fin_thickness_m) * spec.length_m
    perimeter = 2 * (spec.length_m + spec.fin_thickness_m)
    fin_area = perimeter * spec.fin_height_m + spec.length_m * spec.fin_thickness_m
    area = base + spec.fin_count * fin_area
    corrected_length = spec.fin_height_m + spec.length_m * spec.fin_thickness_m / perimeter
    m = math.sqrt(spec.convection_w_m2k * perimeter / (spec.conductivity_w_mk * spec.length_m * spec.fin_thickness_m))
    ml = m * corrected_length
    efficiency = math.tanh(ml) / ml if ml else 1.0
    # At zero fin height the top surface is part of the flat base.
    if spec.fin_height_m == 0:
        efficiency = 1.0
    conductance = spec.convection_w_m2k * (base + spec.fin_count * fin_area * efficiency)
    ambient_k = spec.ambient_c + 273.15
    radiation_factor = spec.emissivity * 5.670374419e-8 * area

    def losses(delta):
        convection = conductance * delta
        radiation = radiation_factor * delta * (2 * ambient_k + delta) * (
            (ambient_k + delta) ** 2 + ambient_k ** 2)
        return convection, radiation

    if spec.power_w:
        low, high = 0.0, 1.0
        while sum(losses(high)) < spec.power_w:
            high *= 2
        for _ in range(100):
            mid = (low + high) / 2
            if sum(losses(mid)) < spec.power_w:
                low = mid
            else:
                high = mid
        delta = (low + high) / 2
        resistance = delta / spec.power_w
    else:
        delta = 0.0
        resistance = 1 / (conductance + 4 * radiation_factor * ambient_k ** 3)
    convective, radiative = losses(delta)
    junction = spec.ambient_c + delta + spec.power_w * (spec.junction_case_c_w + spec.case_sink_c_w)
    # Subtracting the fin widths rounds on the scale of the full array, even
    # when the remaining space is small. Share that allowance across the gaps.
    gap_roundoff = 2 * math.ulp(spec.width_m) / (spec.fin_count - 1)
    choked = spec.min_boundary_gap_m - gap > gap_roundoff
    # At zero power the junction temperature is the supplied ambient exactly.
    temperature_scale = max(abs(spec.ambient_c), delta, abs(spec.max_junction_c))
    junction_roundoff = 2 * math.ulp(temperature_scale) if spec.power_w else 0.0
    overheated = junction - spec.max_junction_c > junction_roundoff
    return ThermalResult(gap, area, efficiency, convective, radiative, resistance,
                         junction, choked, overheated)
