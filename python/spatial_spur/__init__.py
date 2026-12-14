"""Spatial correlation-robust inference and spatial unit root diagnostics."""

from ._native import TiedEigenspaceError, build_info
from ._model import as_spatial_fit, spatial_fit
from .scpc import SCPCResult, scpc
from .spur import (
    HalfLifePointResult,
    HalfLifeResult,
    PipelineResult,
    Simulation,
    TestResult,
    load_chetty_data,
    spur,
    spurhalflife,
    spurhalflife_point,
    spurtest,
    spurtest_i0,
    spurtest_i0resid,
    spurtest_i1,
    spurtest_i1resid,
    spurtransform,
    standardize,
)
from .svp import SVPScaleResult, SVPTestResult, svpscale, svptest

__version__ = build_info()["package_version"]

__all__ = [
    "HalfLifePointResult",
    "HalfLifeResult",
    "PipelineResult",
    "SCPCResult",
    "SVPScaleResult",
    "SVPTestResult",
    "Simulation",
    "TestResult",
    "TiedEigenspaceError",
    "as_spatial_fit",
    "__version__",
    "build_info",
    "load_chetty_data",
    "scpc",
    "spatial_fit",
    "spur",
    "spurhalflife",
    "spurhalflife_point",
    "spurtest",
    "spurtest_i0",
    "spurtest_i0resid",
    "spurtest_i1",
    "spurtest_i1resid",
    "spurtransform",
    "standardize",
    "svpscale",
    "svptest",
]
