"""Allow ``python -m ci_guards`` as a convenience alias."""

from .check import main

raise SystemExit(main())
