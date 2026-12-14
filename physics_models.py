"""Physics models for acoustic pipes and flexural metal bars."""

from dataclasses import dataclass
from typing import Optional
import numpy as np

# Standard material densities (kg/m^3) for common metal bar samples
MATERIAL_DENSITIES: dict[str, float] = {
    "aluminium": 2700.0,
    "brass": 8500.0,
    "steel": 7850.0,
    "copper": 8960.0,
}


@dataclass
class PipeAnalysisResult:
    """Results from open-open acoustic pipe mode analysis."""

    theoretical_speed_m_s: float
    experimental_slope_hz: float
    effective_length_m: Optional[float]
    theoretical_end_correction_m: Optional[float]
    experimental_end_correction_m: Optional[float]
    experimental_speed_m_s: Optional[float]


@dataclass
class BarAnalysisResult:
    """Results from free-free flexural bar analysis."""

    f1_hz: float
    youngs_modulus_pa: float
    youngs_modulus_gpa: float
    density_kg_m3: float
    cross_section: str


def speed_of_sound(temp_c: float) -> float:
    """Compute theoretical speed of sound in air v(T) = 331.3 + 0.606 * T (m/s)."""
    return 331.3 + 0.606 * temp_c


def analyze_open_open_pipe(
    resonant_freqs: np.ndarray,
    length_m: Optional[float] = None,
    diameter_m: Optional[float] = None,
    temp_c: float = 25.0,
    mode_indices: Optional[np.ndarray] = None,
) -> PipeAnalysisResult:
    """Analyze open-open cylindrical pipe modes: f_n = n * v / [2 * (L + 0.6 * D)].

    Uses linear regression of f_n vs. mode index n to determine the fundamental
    frequency spacing (slope), effective acoustic length, and end-correction.
    """
    freqs = np.asarray(resonant_freqs, dtype=float)
    if len(freqs) == 0:
        raise ValueError("At least one resonant frequency is required.")

    if mode_indices is None:
        # Infer harmonic mode numbers relative to the first detected peak
        n_vals = np.round(freqs / freqs[0]).astype(float)
        n_vals[n_vals < 1] = 1.0
    else:
        n_vals = np.asarray(mode_indices, dtype=float)

    if len(freqs) >= 2 and len(np.unique(n_vals)) >= 2:
        slope, _ = np.polyfit(n_vals, freqs, 1)
    else:
        slope = float(freqs[0] / n_vals[0])

    v_theo = speed_of_sound(temp_c)
    effective_length = v_theo / (2.0 * slope) if slope > 0 else None

    theo_end_corr = 0.6 * diameter_m if diameter_m is not None else None
    exp_end_corr = (
        (effective_length - length_m)
        if (effective_length is not None and length_m is not None)
        else None
    )

    exp_speed = None
    if length_m is not None and diameter_m is not None:
        exp_speed = 2.0 * slope * (length_m + 0.6 * diameter_m)
    elif length_m is not None:
        exp_speed = 2.0 * slope * length_m

    return PipeAnalysisResult(
        theoretical_speed_m_s=v_theo,
        experimental_slope_hz=float(slope),
        effective_length_m=effective_length,
        theoretical_end_correction_m=theo_end_corr,
        experimental_end_correction_m=exp_end_corr,
        experimental_speed_m_s=exp_speed,
    )


def analyze_free_free_bar(
    f1_hz: float,
    length_m: float,
    thickness_m: float,
    density_kg_m3: float,
    cross_section: str = "rectangular",
) -> BarAnalysisResult:
    """Compute Young's modulus Y from fundamental flexural mode f1 of a free-free bar.

    Governing equation: f1 = (22.373 / (2 * pi * L^2)) * sqrt(Y * I / (rho * A))
    For rectangular bar of thickness h: A / I = 12 / h^2
    For cylindrical rod of diameter d:  A / I = 16 / d^2
    """
    if length_m <= 0 or thickness_m <= 0 or density_kg_m3 <= 0 or f1_hz <= 0:
        raise ValueError("All bar dimensions, density, and frequency must be positive.")

    section = cross_section.lower().strip()
    if section == "rectangular":
        area_over_i = 12.0 / (thickness_m ** 2)
    elif section in ("cylindrical", "circular"):
        area_over_i = 16.0 / (thickness_m ** 2)
        section = "cylindrical"
    else:
        raise ValueError(f"Unsupported cross_section '{cross_section}'. Use 'rectangular' or 'cylindrical'.")

    prefactor = (2.0 * np.pi * (length_m ** 2) * f1_hz) / 22.373
    youngs_modulus_pa = (prefactor ** 2) * density_kg_m3 * area_over_i

    return BarAnalysisResult(
        f1_hz=float(f1_hz),
        youngs_modulus_pa=float(youngs_modulus_pa),
        youngs_modulus_gpa=float(youngs_modulus_pa / 1e9),
        density_kg_m3=float(density_kg_m3),
        cross_section=section,
    )
