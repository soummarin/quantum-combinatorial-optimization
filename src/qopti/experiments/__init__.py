"""Study registry: maps the ``type`` of an experiment file to its implementation."""

from qopti.experiments.adaptive import adaptive_study
from qopti.experiments.studies import (
    mitigation_study,
    penalty_study,
    resource_study,
    success_study,
)

STUDIES = {
    "adaptive": adaptive_study,
    "mitigation": mitigation_study,
    "penalty": penalty_study,
    "resources": resource_study,
    "success_probability": success_study,
}

__all__ = ["STUDIES"]
