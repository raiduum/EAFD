class EAFDDatasetError(Exception):
    """Base exception for expected Dataset-stage failures."""


class ConfigurationError(EAFDDatasetError):
    """Raised when a configuration is incomplete or inconsistent."""


class MappingError(EAFDDatasetError):
    """Raised when strict metadata mapping cannot be completed safely."""


class OutputExistsError(EAFDDatasetError):
    """Raised when a run would overwrite an existing artifact."""
