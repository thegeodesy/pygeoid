"""Record future editions separately from the verified release inventory."""

import json
from pathlib import Path
from types import SimpleNamespace

import providers
from thegeodesy.data import monitoring


def main():
    selected, pending = providers.release_inventories()
    monitoring.validate(selected)
    for path, entries in (
        ("source-inventory.json", selected),
        ("pending-sources.json", pending),
    ):
        data = dict(project=providers.PROJECT, inventory=entries)
        Path(path).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    for key, item in pending.items():
        print(f"{key} pending, excluded from qualification. {item['reason']}")

    # The shared runner binds the exact inventory to both distributions
    # and enforces the access and evidence policy of every selected entry.
    candidate = SimpleNamespace(
        PROJECT=providers.PROJECT, inventory=lambda: selected, probe=providers.probe
    )
    monitoring.run(candidate, Path(__file__).resolve().parents[1] / "workflows")


if __name__ == "__main__":
    main()
