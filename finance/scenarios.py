"""Szenario-What-If-Kern — Re-Export-Shim.

Der kanonische Quelltext dieser Engine lebt im eigenständigen Projekt:

    C:\\Users\\PC\\Finanzplanung\\finanzplanung\\core.py

(Override via Env ``FINANZPLANUNG_HOME``.) Dieses Modul existiert nur,
damit bestehende Imports (``finance.db_schema``, ``finance.tools``, Tests)
unverändert weiterlaufen — die Logik selbst ist hier NICHT mehr definiert.
"""
from __future__ import annotations

import os as _os
import sys as _sys

_FP_HOME = _os.environ.get("FINANZPLANUNG_HOME", r"C:\Users\PC\Finanzplanung")
if _FP_HOME not in _sys.path:
    _sys.path.insert(0, _FP_HOME)

from finanzplanung.core import (  # noqa: E402,F401
    apply_assumptions,
    assumptions_from_json,
    assumptions_to_json,
    validate_assumption,
)

__all__ = [
    "apply_assumptions",
    "assumptions_from_json",
    "assumptions_to_json",
    "validate_assumption",
]
