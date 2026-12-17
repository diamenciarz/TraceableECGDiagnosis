"""CLI entry: ``python -m kb.make_demo_showcase`` (implementation in ``ecgpipeline``)."""

from ecgpipeline.demo_showcase import *  # noqa: F403
from ecgpipeline.demo_showcase import main

if __name__ == "__main__":
    raise SystemExit(main())
