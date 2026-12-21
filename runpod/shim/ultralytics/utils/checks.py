from packaging.version import Version


def check_version(current="0.0.0", minimum="0.0.0", name="version", hard=False, **kwargs):
    ok = Version(str(current)) >= Version(str(minimum))
    if hard and not ok:
        raise ModuleNotFoundError(f"{name}>={minimum} required, found {current}")
    return ok


def check_requirements(requirements=(), **kwargs):
    """No-op: requirements are installed by setup.sh, never at run time."""
    return True
