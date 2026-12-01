class DomainError(Exception):
    """Base class for domain rule violations."""


class InvalidStateTransition(DomainError):
    """Raised when an entity is asked to move to a state it cannot reach."""
