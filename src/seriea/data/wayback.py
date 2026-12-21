"""Reading old copies of web pages from the Internet Archive.

The Internet Archive (https://web.archive.org), through its "Wayback
Machine", regularly saves copies of public web pages, so that pages can still
be read after the original site changes or disappears. Each saved copy is
called a *snapshot* and is identified by the moment it was taken, written as a
14-digit *timestamp*: ``20240908070353`` means 8 September 2024 at 07:03:53
(UTC).

We need it because Understat, our source of historical xG, has been offline
since November 2026, while the Archive kept copies of its pages. This module
knows nothing about football: it only offers the two operations we need,
which could serve any other archived source in the future.

1. :func:`list_snapshots` asks the Archive which snapshots of a page exist,
   using its public "CDX" search service. This is cheap: a small list, no page
   content.
2. :func:`fetch_snapshot` downloads one snapshot exactly as it was originally
   served. We ask for the *raw* version (the ``id_`` marker in the address),
   without the banner and the rewritten links the Archive adds when you browse
   a page in your web browser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from urllib.parse import urlencode

from seriea.data.http import DownloadError, HttpClient

HOST = "web.archive.org"
CDX_URL = f"https://{HOST}/cdx/search/cdx"


@dataclass(frozen=True)
class Snapshot:
    """One saved copy of a web page.

    Attributes:
        timestamp: When the copy was taken, as ``YYYYMMDDhhmmss`` (UTC).
        original_url: The address of the page that was saved.
        length: The size of the copy as the Archive stores it, in bytes. The
            Archive stores pages compressed, so this is smaller than the page
            itself, but it is still a good hint of how much content it holds.
    """

    timestamp: str
    original_url: str
    length: int

    @property
    def taken_on(self) -> date:
        """The day the copy was taken."""
        return date(int(self.timestamp[:4]), int(self.timestamp[4:6]), int(self.timestamp[6:8]))

    @property
    def raw_url(self) -> str:
        """The address that returns this copy exactly as originally served.

        The ``id_`` right after the timestamp asks the Archive for the original
        bytes, without the additions it makes for human visitors.
        """
        return f"https://{HOST}/web/{self.timestamp}id_/{self.original_url}"


def list_snapshots(
    page: str,
    client: HttpClient,
    *,
    since: date | None = None,
    until: date | None = None,
) -> list[Snapshot]:
    """List the snapshots of ``page`` that the Archive holds, oldest first.

    Only snapshots of successful page loads (HTTP status 200) are returned:
    the Archive also records error pages and redirects, which are useless to us.

    Args:
        page: The page address without ``https://``, e.g.
            ``"understat.com/league/Serie_A/2023"``. The match is exact: other
            pages of the same site are not included.
        client: The HTTP client to use; ``web.archive.org`` must be allowed.
        since: If given, skip snapshots taken before this day.
        until: If given, skip snapshots taken after this day.

    Raises:
        DownloadError: If the Archive cannot be reached or answers with
            something that is not the expected list.
    """
    query = {
        "url": page,
        "output": "json",
        "filter": "statuscode:200",
        "fl": "timestamp,original,length",
    }
    # The CDX service accepts dates in the same compact form as timestamps; a
    # day (YYYYMMDD) covers that whole day.
    if since is not None:
        query["from"] = since.strftime("%Y%m%d")
    if until is not None:
        query["to"] = until.strftime("%Y%m%d")

    content = client.get_bytes(f"{CDX_URL}?{urlencode(query)}")
    try:
        rows = json.loads(content) if content.strip() else []
    except json.JSONDecodeError as exc:
        raise DownloadError(f"The Archive returned an unreadable snapshot list for {page}") from exc

    # The answer is a list of rows; the first one holds the column names
    # (["timestamp", "original", "length"]) and is skipped.
    snapshots = []
    for row in rows[1:]:
        if not (isinstance(row, list) and len(row) == 3 and str(row[2]).isdigit()):
            raise DownloadError(f"Unexpected row in the Archive's snapshot list: {row!r}")
        snapshots.append(Snapshot(timestamp=row[0], original_url=row[1], length=int(row[2])))
    return snapshots


def fetch_snapshot(snapshot: Snapshot, client: HttpClient) -> bytes:
    """Download a snapshot as originally served and return its content.

    The Archive sometimes answers with a redirect to a nearby snapshot of the
    same page (for example when two copies were taken seconds apart). The
    client follows it, since it stays on ``web.archive.org``; that is why
    callers should check the *content* they receive rather than assume which
    copy it came from.
    """
    return client.get_bytes(snapshot.raw_url)
