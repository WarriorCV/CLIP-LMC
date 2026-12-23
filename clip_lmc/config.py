"""Oxford model and optimization schedule."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    seed: int = 11
    ablation: str = "RPS"
    widths: tuple = ((512, 1024, 1024), (64, 128, 256), (64, 128, 256))
    dim: int = 256
    batch_size: int = 200
    epochs: int = 50
    mse_steps: int = 10
    lr: float = 0.001
    alpha: float = 1.0
    beta: float = 1.0
    delay: int = 5
    ramp_end: int = 30

    def __post_init__(self):
        if self.ablation not in ("R", "RP", "RS", "RPS"):
            raise ValueError("Unknown objective")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must fit an unsigned 32-bit integer")

    @property
    def p2_enabled(self):
        return "P" in self.ablation

    def weight(self, epoch):
        """P1 schedule. Epoch indices begin at zero."""
        if "P" not in self.ablation:
            return 0.0
        fraction = (epoch - self.delay) / (self.ramp_end - self.delay)
        return self.alpha * min(1.0, max(0.0, fraction))
