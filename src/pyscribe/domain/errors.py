class InvalidTransitionError(RuntimeError):
    """An action is not allowed in the current state, e.g. pausing twice."""
