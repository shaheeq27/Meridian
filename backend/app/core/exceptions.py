class MeridianBackendError(Exception):
    """Base exception for backend domain and upstream integration errors."""


class UpstreamTimeoutError(MeridianBackendError):
    """Raised when an upstream weather or geocoding API request times out."""


class UpstreamServiceError(MeridianBackendError):
    """Raised when an upstream weather or geocoding API fails or returns an error status."""


class MalformedUpstreamResponseError(MeridianBackendError):
    """Raised when an upstream response is invalid JSON or violates expected schema."""
