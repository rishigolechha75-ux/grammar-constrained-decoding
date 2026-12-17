"""Exception types. Every one derives from GrammarError."""


class GrammarError(Exception):
    """The grammar is malformed or cannot be compiled."""


class GrammarTooLarge(GrammarError):
    """Expansion (usually a large bounded repeat) exceeded the state limit."""


class LeftRecursion(GrammarError):
    """A rule can call itself without consuming input, so the stack would grow forever."""


class Unsatisfiable(GrammarError):
    """No string at all matches the grammar or schema."""


class UnsupportedSchema(GrammarError):
    """The schema uses a constraint that this compiler cannot enforce exactly."""
