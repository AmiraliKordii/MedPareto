
"""MedPareto V2.1 — Protocol configuration."""

from dataclasses import dataclass, asdict
import hashlib
import json
import math


@dataclass(frozen=True, slots=True)
class ProtocolConfig:
    protocol_version: str = "2.1"

    # Diagnostic constraints
    delta_se: float = 0.03
    delta_sp: float = 0.03
    min_sensitivity: float = 0.85
    min_specificity: float = 0.80

    # Separate multiplicity budgets
    alpha_accept: float = 0.05
    alpha_reject: float = 0.05

    # Candidate family
    n_candidates: int = 3

    # Numerical inference
    inversion_tolerance: float = 1e-12

    # Monte Carlo simulation
    master_seed: int = 20261218
    n_replicates: int = 10_000

    # Computational benchmarking
    batch_size: int = 1
    n_blocks: int = 10
    runs_per_block: int = 100
    warmup_runs: int = 30

    # Practical benefit constraints
    min_size_reduction: float = 0.20
    min_p95_reduction: float = 0.10
    max_objective_worsening: float = 0.05
    min_stable_blocks: int = 8

    # Deterministic recommendation
    latency_tolerance: float = 0.05

    def __post_init__(self) -> None:
        """Reject invalid protocol configurations."""

        if self.protocol_version != "2.1":
            raise ValueError("Unsupported protocol version.")

        probability_fields = (
            "delta_se",
            "delta_sp",
            "min_sensitivity",
            "min_specificity",
            "alpha_accept",
            "alpha_reject",
        )

        for name in probability_fields:
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value < 1
            ):
                raise ValueError(
                    f"{name} must be finite and in (0, 1)."
                )

        integer_fields = (
            "n_candidates",
            "master_seed",
            "n_replicates",
            "batch_size",
            "n_blocks",
            "runs_per_block",
            "warmup_runs",
            "min_stable_blocks",
        )

        for name in integer_fields:
            value = getattr(self, name)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if not 1 <= self.n_candidates <= 5:
            raise ValueError(
                "Candidate count must be between 1 and 5."
            )

        if self.batch_size != 1:
            raise ValueError("V2.1 requires batch size one.")

        if self.min_stable_blocks > self.n_blocks:
            raise ValueError(
                "Stable blocks cannot exceed total blocks."
            )

        benefit_fields = (
            "min_size_reduction",
            "min_p95_reduction",
            "max_objective_worsening",
            "latency_tolerance",
        )

        for name in benefit_fields:
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(
                    f"{name} must be finite and in [0, 1)."
                )

        if (
            isinstance(self.inversion_tolerance, bool)
            or not isinstance(
                self.inversion_tolerance, (int, float)
            )
            or not math.isfinite(self.inversion_tolerance)
            or not 0 < self.inversion_tolerance <= 1e-12
        ):
            raise ValueError("Invalid inversion tolerance.")

    @property
    def acceptance_family_size(self) -> int:
        """K candidates plus the reference."""
        return self.n_candidates + 1

    @property
    def rejection_family_size(self) -> int:
        """Four endpoints per candidate, two for reference."""
        return 4 * self.n_candidates + 2

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        """Deterministic JSON serialization."""
        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def fingerprint(self) -> str:
        """SHA-256 configuration fingerprint."""
        return hashlib.sha256(
            self.to_json().encode("utf-8")
        ).hexdigest()
