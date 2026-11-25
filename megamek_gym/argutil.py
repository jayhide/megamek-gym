"""Small argparse helpers shared by the CLI scripts."""


def strtobool(value: str) -> bool:
    """Parse a command-line truth value ("true" / "false", "1" / "0", ...).

    Same accepted spellings as ``distutils.util.strtobool``, which Python
    3.12 removed from the standard library; raises ``ValueError`` otherwise.
    """
    text = str(value).strip().lower()
    if text in ("y", "yes", "t", "true", "on", "1"):
        return True
    if text in ("n", "no", "f", "false", "off", "0"):
        return False
    raise ValueError(f"invalid truth value {value!r}")
