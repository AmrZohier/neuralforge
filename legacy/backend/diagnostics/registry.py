from backend.diagnostics.rules.overfitting import OverfittingRule
from backend.diagnostics.rules.lr_too_high import LRTooHighRule
from backend.diagnostics.base import DiagnosticRule
from typing import List

def get_all_rules() -> List[DiagnosticRule]:
    return [
        OverfittingRule(),
        LRTooHighRule()
    ]
