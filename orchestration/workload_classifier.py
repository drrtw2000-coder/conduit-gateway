"""
Thin wrapper over brain.workloads for use during enrichment.
"""

from brain.workloads import classify_workload
from kernel.types import CanonicalRequest, WorkloadClass


def enrich_workload(req: CanonicalRequest) -> WorkloadClass:
    return classify_workload(req)
