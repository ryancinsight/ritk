"""Type stubs for the ``_ritk.registration`` submodule (PyO3/maturin).

All signatures derived from ``ritk-python/src/registration/``.
"""

from __future__ import annotations

from typing import Any

from ritk._ritk.connectome import Parcellation
from ritk._ritk.image import Image

class GlobalMiOptions:
    transform_type: str
    num_mi_bins: int
    maximum_iterations: int
    tolerance: float
    step_multiplier: float
    def __init__(
        self,
        transform_type: str = "rigid",
        num_mi_bins: int = 32,
        maximum_iterations: int = 100,
        tolerance: float = 1e-6,
        step_multiplier: float = 1.0,
    ) -> None: ...

def demons_register(
    fixed: Image,
    moving: Image,
    max_iterations: int = 50,
    sigma_diffusion: float = 1.0,
) -> tuple[Image, Image]: ...
def diffeomorphic_demons_register(
    fixed: Image,
    moving: Image,
    max_iterations: int = 50,
    sigma_diffusion: float = 1.5,
    n_squarings: int = 6,
) -> tuple[Image, Image]: ...
def symmetric_demons_register(
    fixed: Image,
    moving: Image,
    max_iterations: int = 50,
    sigma_diffusion: float = 1.5,
) -> tuple[Image, Image]: ...
def inverse_consistent_demons_register(
    fixed: Image,
    moving: Image,
    max_iterations: int = 50,
    sigma_diffusion: float = 1.5,
    inverse_consistency_weight: float = 0.5,
    n_squarings: int = 6,
) -> tuple[Image, Image]: ...

class MultiResDemonsOptions:
    """Options for :func:`multires_demons_register`.

    Raises:
        ValueError: if variant is not "thirion", "classic" or "diffeomorphic"
            (case-insensitive; stored lower-cased).
    """

    max_iterations: int
    sigma_diffusion: float
    levels: int
    variant: str
    n_squarings: int
    def __init__(
        self,
        max_iterations: int = 50,
        sigma_diffusion: float = 1.0,
        levels: int = 3,
        variant: str = "thirion",
        n_squarings: int = 6,
    ) -> None: ...

def multires_demons_register(
    fixed: Image,
    moving: Image,
    opts: MultiResDemonsOptions | None = None,
) -> tuple[Image, Image]: ...
def level_set_motion_register(
    fixed: Image,
    moving: Image,
    number_of_iterations: int = 20,
    smoothing_sigma: float = 1.0,
    intensity_difference_threshold: float = 0.001,
) -> tuple[Image, Image]:
    """Level-set motion registration (Thirion demons variant with fixed-image gradient).
    ITK Parity: LevelSetMotionRegistrationFilter.

    Raises:
        ValueError: if smoothing_sigma is negative, NaN or infinite (0 disables
            smoothing).
    """
    ...

class SynConfig:
    """Options for :func:`syn_register`."""

    max_iterations: int
    sigma_smooth: float
    cc_radius: int
    gradient_step: float
    convergence_threshold: float
    def __init__(
        self,
        max_iterations: int = 100,
        sigma_smooth: float = 3.0,
        cc_radius: int = 2,
        gradient_step: float = 0.25,
        convergence_threshold: float = 1e-8,
    ) -> None: ...

def syn_register(
    fixed: Image,
    moving: Image,
    opts: SynConfig | None = None,
) -> tuple[Image, Image]:
    """Greedy SyN registration with local cross-correlation.

    Raises:
        ValueError: if opts.sigma_smooth is negative, NaN or infinite (0
            disables smoothing).
    """
    ...

class BSplineFfdConfig:
    """Options for :func:`bspline_ffd_register`."""

    initial_control_spacing: int
    num_levels: int
    max_iterations: int
    learning_rate: float
    regularization_weight: float
    def __init__(
        self,
        initial_control_spacing: int = 8,
        num_levels: int = 3,
        max_iterations: int = 100,
        learning_rate: float = 0.01,
        regularization_weight: float = 0.001,
    ) -> None: ...

def bspline_ffd_register(
    fixed: Image,
    moving: Image,
    opts: BSplineFfdConfig | None = None,
) -> Image: ...

class MultiResSynOptions:
    """Options for :func:`multires_syn_register`.

    ``inverse_consistency`` is "relaxed" or "enforced" (case-insensitive on
    input, lower-case on read).

    Raises:
        ValueError: if inverse_consistency is neither.
    """

    num_levels: int
    iterations: list[int] | None
    sigma_smooth: float
    cc_radius: int
    inverse_consistency: str
    gradient_step: float
    convergence_threshold: float
    def __init__(
        self,
        num_levels: int = 3,
        iterations: list[int] | None = None,
        sigma_smooth: float = 3.0,
        cc_radius: int = 2,
        inverse_consistency: str = "enforced",
        gradient_step: float = 0.25,
        convergence_threshold: float = 1e-8,
    ) -> None: ...

def multires_syn_register(
    fixed: Image,
    moving: Image,
    opts: MultiResSynOptions | None = None,
) -> tuple[Image, Image]:
    """Multi-resolution SyN registration.

    Raises:
        ValueError: if opts.sigma_smooth is negative, NaN or infinite (0
            disables smoothing).
    """
    ...

class BSplineSynOptions:
    """Options for :func:`bspline_syn_register`."""

    max_iterations: int
    control_spacing_z: int
    control_spacing_y: int
    control_spacing_x: int
    sigma_smooth: float
    cc_radius: int
    regularization_weight: float
    gradient_step: float
    def __init__(
        self,
        max_iterations: int = 100,
        control_spacing_z: int = 8,
        control_spacing_y: int = 8,
        control_spacing_x: int = 8,
        sigma_smooth: float = 1.0,
        cc_radius: int = 2,
        regularization_weight: float = 0.001,
        gradient_step: float = 0.25,
    ) -> None: ...

def bspline_syn_register(
    fixed: Image,
    moving: Image,
    opts: BSplineSynOptions | None = None,
) -> tuple[Image, Image]:
    """BSpline SyN registration.

    Raises:
        ValueError: if opts.sigma_smooth is negative, NaN or infinite (0
            disables smoothing).
    """
    ...

class LddmmConfig:
    """Options for :func:`lddmm_register`."""

    max_iterations: int
    num_time_steps: int
    kernel_sigma: float
    learning_rate: float
    regularization_weight: float
    def __init__(
        self,
        max_iterations: int = 50,
        num_time_steps: int = 10,
        kernel_sigma: float = 2.0,
        learning_rate: float = 0.1,
        regularization_weight: float = 1.0,
    ) -> None: ...

def lddmm_register(
    fixed: Image,
    moving: Image,
    opts: LddmmConfig | None = None,
) -> tuple[Image, Image]: ...

class AtlasBuildOptions:
    """Options for :func:`build_atlas`."""

    max_iterations: int
    convergence_threshold: float
    syn_iterations: list[int] | None
    sigma_smooth: float
    cc_radius: int
    gradient_step: float
    def __init__(
        self,
        max_iterations: int = 5,
        convergence_threshold: float = 0.01,
        syn_iterations: list[int] | None = None,
        sigma_smooth: float = 3.0,
        cc_radius: int = 2,
        gradient_step: float = 0.25,
    ) -> None: ...

def build_atlas(
    subjects: list[Image],
    opts: AtlasBuildOptions | None = None,
) -> tuple[Image, list[float]]:
    """Groupwise atlas construction with multi-resolution SyN.

    Raises:
        ValueError: if opts.sigma_smooth is negative, NaN or infinite (0
            disables smoothing).
    """
    ...

def majority_vote_fusion(
    atlas_labels: list[Image],
) -> tuple[Image, Image]: ...
def joint_label_fusion_py(
    target: Image,
    atlas_images: list[Image],
    atlas_labels: list[Image],
    patch_radius: int = 2,
    *,
    alpha: float = 0.1,
    error_exponent: float = 2.0,
    normalize_patches: bool = True,
) -> tuple[Image, Image]: ...

# -- Atlas-driven subject parcellation -----------------------------------------

class AtlasParcellationResult:
    @property
    def parcellation(self) -> Parcellation: ...
    @property
    def agreement(self) -> Any: ...
    @property
    def registration_quality(self) -> list[float]: ...

def parcellate_with_atlases(
    subject: Image,
    atlas_intensities: list[Image],
    atlas_labels: list[Image],
    fusion: str = "majority",
    iterations: list[int] | None = None,
    patch_radius: int = 2,
    *,
    alpha: float = 0.1,
    region_names: list[tuple[int, str]] | None = None,
    error_exponent: float = 2.0,
    normalize_patches: bool = True,
) -> AtlasParcellationResult: ...

# -- Global affine/rigid Mutual Information registration -----------------------

def global_mi_register(
    fixed: Image,
    moving: Image,
    opts: GlobalMiOptions | None = None,
) -> tuple[list[float], float, dict[str, Any]]: ...
