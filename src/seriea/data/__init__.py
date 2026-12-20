"""The data layer: getting match data, cleaning it and checking it.

This package turns files published on the internet into one clean,
trustworthy table of Serie A matches. Its modules, in the order the data flows
through them:

* ``http``: downloads files safely;
* ``football_data``: reads the football-data.co.uk files;
* ``validation``: checks the resulting table for mistakes;
* ``storage``: saves files without risk of leaving them half-written;
* ``pipeline``: runs the steps above in order, and reads the result back;
* ``summary``: produces overviews of the table.

Most code only needs the two functions re-exported here::

    from seriea.data import load_matches
    matches = load_matches()   # after running `seriea update` once
"""

from seriea.data.pipeline import load_matches, update_matches

__all__ = ["load_matches", "update_matches"]
