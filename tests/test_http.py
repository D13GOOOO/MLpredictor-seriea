"""Tests for the safe download client (``seriea.data.http``).

These tests matter for security: they prove that the client refuses
addresses it should not contact, including when a server tries to redirect it
elsewhere, and that it enforces its limits. They run entirely against a fake
session, so no real request is ever made.
"""

import pytest

from seriea.data.http import DownloadError, HttpClient, NotFoundError
from tests.helpers import FakeResponse, FakeSession

GOOD_URL = "https://football-data.co.uk/file.csv"


def make_client(
    responses: dict[str, FakeResponse], **kwargs: int
) -> tuple[HttpClient, FakeSession]:
    """Create a client wired to a fake session serving ``responses``.

    ``min_interval=0`` removes the polite pause between requests, which would
    only slow the tests down. Extra keyword arguments go to the client.
    """
    session = FakeSession(responses)
    client = HttpClient(session=session, min_interval=0, **kwargs)  # type: ignore[arg-type]
    return client, session


def test_downloads_allowed_url() -> None:
    """The ordinary case: an allowed HTTPS address returns its content."""
    client, _ = make_client({GOOD_URL: FakeResponse(200, b"data")})
    assert client.get_bytes(GOOD_URL) == b"data"


@pytest.mark.parametrize(
    "url",
    [
        "http://football-data.co.uk/file.csv",  # not HTTPS
        "https://evil.example.com/file.csv",  # host not allowed
        "https://football-data.co.uk.evil.example.com/file.csv",  # look-alike host
        "https://user:pass@football-data.co.uk/file.csv",  # credentials in URL
    ],
)
def test_refuses_urls_breaking_the_rules(url: str) -> None:
    """Each rule is enforced *before* any request leaves the computer."""
    client, session = make_client({})
    with pytest.raises(DownloadError):
        client.get_bytes(url)
    assert session.requested == []


def test_follows_redirect_to_allowed_host() -> None:
    """A redirect to another allowed host is followed normally."""
    target = "https://www.football-data.co.uk/file.csv"
    client, _ = make_client(
        {GOOD_URL: FakeResponse(302, location=target), target: FakeResponse(200, b"ok")}
    )
    assert client.get_bytes(GOOD_URL) == b"ok"


def test_refuses_redirect_to_other_host() -> None:
    """A redirect towards a host outside the allowlist is refused, not followed.

    Only the first, legitimate address is requested.
    """
    client, session = make_client(
        {GOOD_URL: FakeResponse(302, location="https://evil.example.com/x")}
    )
    with pytest.raises(DownloadError, match="allowlist"):
        client.get_bytes(GOOD_URL)
    assert session.requested == [GOOD_URL]


def test_stops_redirect_loops() -> None:
    """An address that redirects to itself does not keep the client busy forever."""
    client, _ = make_client({GOOD_URL: FakeResponse(302, location=GOOD_URL)})
    with pytest.raises(DownloadError, match="redirects"):
        client.get_bytes(GOOD_URL)


def test_404_raises_not_found() -> None:
    """A 404 has its own error type, because callers sometimes expect it."""
    client, _ = make_client({})
    with pytest.raises(NotFoundError):
        client.get_bytes(GOOD_URL)


def test_other_errors_raise_download_error() -> None:
    """Any other failure status becomes a DownloadError that names the status code."""
    client, _ = make_client({GOOD_URL: FakeResponse(500)})
    with pytest.raises(DownloadError, match="500"):
        client.get_bytes(GOOD_URL)


def test_enforces_size_limit() -> None:
    """A body even one byte larger than the limit is rejected."""
    client, _ = make_client({GOOD_URL: FakeResponse(200, b"x" * 101)}, max_bytes=100)
    with pytest.raises(DownloadError, match="exceeds"):
        client.get_bytes(GOOD_URL)
