"""Spatial correlation-robust inference and spatial unit root diagnostics."""

from ._model import as_spatial_fit, spatial_fit
from ._native import TiedEigenspaceError, build_info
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
    "__version__",
    "as_spatial_fit",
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
