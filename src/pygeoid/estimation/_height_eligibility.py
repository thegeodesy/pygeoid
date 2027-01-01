"""Explicit provenance eligibility for independent height comparisons."""

import numpy as np


def _identifier(value):
    if isinstance(value, str) and value.strip():
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return value
    raise ValueError("Expected a nonempty name or integer ID")


def _identities(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected a collection of identities")
    return {_identifier(v) for v in values}


def _confirmed(flag):
    if flag is not None and not isinstance(flag, (bool, np.bool_)):
        raise ValueError("Expected a boolean or unknown flag")
    return bool(flag)


def _height_eligibility(rows, *, training, withheld_strata, training_complete):
    """Return boolean eligibility and per-row exclusion reasons.

    Rows are (observation ID, station ID, ancestors, stratum, epoch_ok,
    datum_ok, covered). None flags are unknown, never independently eligible.
    Training must list original and inherited training identities.
    """
    training = _identities(training)
    withheld = _identities(withheld_strata)
    complete = _confirmed(training_complete)
    valid = []
    reasons = []
    ids = set()
    for key, station, ancestors, stratum, epoch, datum, coverage in rows:
        _identifier(key)
        _identifier(station)
        _identifier(stratum)
        inherited = _identities(ancestors)
        if key in ids:
            raise ValueError("Missing or duplicate observation ID")
        ids.add(key)
        reason = []
        if key in training or station in training or inherited & training:
            reason.append("training overlap")
        if not complete:
            reason.append("unknown training provenance")
        if stratum not in withheld:
            reason.append("stratum not withheld")
        for name, flag in (("epoch", epoch), ("datum", datum), ("coverage", coverage)):
            if not _confirmed(flag):
                reason.append(
                    f"{name} unknown" if flag is None else f"{name} incompatible"
                )
        reasons.append(tuple(reason))
        valid.append(not reason)
    return np.asarray(valid, dtype=bool), tuple(reasons)
