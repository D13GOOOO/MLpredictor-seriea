"""Tests for the Internet Archive helpers (``seriea.data.wayback``)."""

from datetime import date
from urllib.parse import parse_qs, urlsplit

import pytest

from seriea.data import wayback
from seriea.data.http import DownloadError, HttpClient
from tests.helpers import CDX, FakeResponse, FakeSession, cdx_response


def make_client(response: FakeResponse) -> tuple[HttpClient, FakeSession]:
    """A client whose every snapshot search receives ``response``."""
    session = FakeSession({f"{CDX}*": response})
    return HttpClient(session=session, min_interval=0), session  # type: ignore[arg-type]


def test_lists_snapshots_and_sends_the_right_query() -> None:
    """Rows become Snapshot objects, and the date limits are sent to the Archive."""
    client, session = make_client(
        cdx_response(("20240908070353", "https://understat.com/league/Serie_A/2023", 152462))
    )

    snapshots = wayback.list_snapshots(
        "understat.com/league/Serie_A/2023", client, since=date(2023, 7, 1), until=date(2024, 8, 31)
    )

    assert snapshots == [
        wayback.Snapshot("20240908070353", "https://understat.com/league/Serie_A/2023", 152462)
    ]
    query = parse_qs(urlsplit(session.requested[0]).query)
    assert query["url"] == ["understat.com/league/Serie_A/2023"]
    assert query["from"] == ["20230701"]
    assert query["to"] == ["20240831"]
    assert query["filter"] == ["statuscode:200"]


def test_no_snapshots_gives_an_empty_list() -> None:
    """The Archive answers an empty body or an empty list when it has nothing."""
    for body in (b"", b"[]"):
        client, _ = make_client(FakeResponse(200, body))
        assert wayback.list_snapshots("example.com", client) == []


@pytest.mark.parametrize("body", [b"not json", b'[["timestamp"], ["2024", "x", "big"]]'])
def test_unexpected_answers_are_errors(body: bytes) -> None:
    """An unreadable answer, or a row of the wrong shape, is reported, not guessed at."""
    client, _ = make_client(FakeResponse(200, body))
    with pytest.raises(DownloadError):
        wayback.list_snapshots("example.com", client)


def test_snapshot_addresses_and_dates() -> None:
    """A snapshot knows the day it was taken and the address of its raw content."""
    snapshot = wayback.Snapshot("20240908070353", "https://understat.com/league/Serie_A", 1)
    assert snapshot.taken_on == date(2024, 9, 8)
    assert snapshot.raw_url == (
        "https://web.archive.org/web/20240908070353id_/https://understat.com/league/Serie_A"
    )
