"""Public exceptions raised when production risk-model inputs are invalid."""


class RiskModelInputError(ValueError):
    """Required point-in-time data is absent or too incomplete for production."""


class RiskModelNumericalError(RuntimeError):
    """A computed risk matrix fails production numerical quality gates."""
