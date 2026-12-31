"""Field names for pre-tokenised ICGEM ocean/atmosphere tide records."""


def _tide_fields(tokens, *, errors):
    """Return named raw tokens in the order declared by ICGEM 2023, p. 8."""
    if errors not in ("no", "formal", "calibrated"):
        raise ValueError("Unsupported tide error layout")
    key = tokens[0] if tokens else None
    if key == "lovnr":
        names = ("degree", "love_number")
    elif key in ("ocs", "acs", "ccs", "oap", "aap", "cap"):
        values = ("C", "S") if key.endswith("cs") else ("A", "P")
        names = ("degree", "order", "direction", "doodson", *values)
        if errors != "no":
            names += tuple(f"sigma_{v}" for v in values)
    else:
        raise ValueError("Unsupported tide record")
    if len(tokens) != len(names) + 1:
        raise ValueError("Wrong tide field count")
    if key != "lovnr" and tokens[3] not in ("pro", "retro"):
        raise ValueError("Invalid tide direction")
    return dict(zip(names, tokens[1:], strict=True))
