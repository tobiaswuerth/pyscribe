class InvalidTransitionError(RuntimeError):
    """An action is not allowed in the current state, e.g. pausing twice."""


class UserError(RuntimeError):
    """A failure whose message tells the user what to do; shown without the class name."""


def describe(error: BaseException) -> str:
    """Return the text a user sees for `error`: its message alone if it is meant for them."""
    return str(error) if isinstance(error, UserError) else f"{type(error).__name__}: {error}"
