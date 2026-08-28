class RawSynthesisError(RuntimeError):
    """Base exception for deterministic, user-actionable pipeline failures."""


class InputContractError(RawSynthesisError):
    """The flat-folder raw-data contract is incomplete or ambiguous."""


class ConfigurationError(RawSynthesisError):
    """The synthesis configuration is invalid."""


class BackendUnavailableError(RawSynthesisError):
    """A requested compute backend is not installed or unavailable."""

