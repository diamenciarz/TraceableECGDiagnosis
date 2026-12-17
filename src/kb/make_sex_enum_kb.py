"""CLI entry: ``python -m kb.make_sex_enum_kb`` (implementation in ``ecgpipeline``)."""

from ecgpipeline.make_sex_enum_kb import *  # noqa: F403
from ecgpipeline.make_sex_enum_kb import main

if __name__ == "__main__":
    raise SystemExit(main())
