"""Make ``python -m seriea ...`` work exactly like the ``seriea`` command.

Python runs this file when the package is started with ``-m``. That is handy
when the ``seriea`` command is not on the PATH, for instance in an environment
that has not been activated.
"""

import sys

from seriea.cli import main

sys.exit(main())
