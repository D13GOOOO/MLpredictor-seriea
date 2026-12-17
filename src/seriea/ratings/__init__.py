"""Team strength ratings computed from match results.

A rating condenses everything a team's past results say about its strength
into a single number, updated after every match. Ratings are computed here,
from our own match table, rather than downloaded: the computation is
transparent, needs no external service, and we can guarantee that the rating
given for a match only uses matches played before it.

Available ratings:

* ``elo``: the classic Elo system, adapted to football.
"""
