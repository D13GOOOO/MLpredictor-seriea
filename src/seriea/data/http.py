"""Safe downloads from the internet.

This project downloads data from free websites. Downloading looks simple, but
done carelessly it can hang forever on a slow server, fill the disk with an
unexpectedly huge file, or be tricked by a redirect into fetching something
from a site we never meant to contact.

To avoid all that, every download in the project goes through one class,
:class:`HttpClient`, which applies these rules in a single place:

* **HTTPS only, and only from approved sites.** The client knows a short list
  of hosts it may contact (an *allowlist*). Any other address is refused
  before a connection is even attempted.
* **Redirects are checked too.** When a server answers "this file has moved,
  go there instead", the client checks the new address against the same rules
  before following it, instead of letting the HTTP library follow it blindly.
* **Nothing waits forever, nothing grows forever.** Every request has a
  timeout, and a response larger than a fixed limit is rejected.
* **Temporary failures are retried.** If a server is momentarily overloaded
  (HTTP 429 "too many requests", or a 5xx server error) the request is tried
  again a few times, waiting a little longer each time.
* **Politeness.** Consecutive requests to the same site are spaced out, so we
  never hammer the free services this project depends on.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from seriea import __version__

log = logging.getLogger(__name__)

DEFAULT_ALLOWED_HOSTS = frozenset(
    {
        "football-data.co.uk",  # results, statistics and odds
        "www.football-data.co.uk",  # same site; it redirects to the address above
        "web.archive.org",  # the Internet Archive, for Understat's historical xG
        "archive-api.open-meteo.com",  # Open-Meteo, the weather at each match
        "en.wikipedia.org",  # Wikipedia, the matches of the European cups and the Coppa Italia
        "it.wikipedia.org",  # Italian Wikipedia, for the oldest Coppa Italia seasons
        "api.football-data.org",  # football-data.org, the fixtures of the season in progress
        "soccer.highlightly.net",  # Highlightly, the line-ups of the season in progress
    }
)
"""The sites the client may contact unless told otherwise.

A new data source must add its host here (or pass its own list to the
client): until then, every request to it is refused.
"""

TIMEOUT_SECONDS = (10.0, 60.0)
"""How long to wait: 10 s to establish the connection, 60 s between bytes received."""

MAX_RESPONSE_BYTES = 20 * 1024 * 1024
"""The largest response accepted: 20 MiB, about a hundred times a season's CSV file."""

MAX_REDIRECTS = 5
"""How many redirects in a row we follow before suspecting a loop and giving up."""

USER_AGENT = f"serie-a-predictor/{__version__} (open-data football research)"
"""How the client introduces itself to servers.

It is honest about being a script and contains no personal information.
"""


class DownloadError(RuntimeError):
    """Raised when a download fails, or when the client refuses to make it.

    The message always says which address was involved and why it failed.
    """


class NotFoundError(DownloadError):
    """Raised when the server answers 404 "not found".

    It is a separate type because callers sometimes expect it: for example the
    file of a season that has not started yet does not exist, and that is
    normal rather than an error.
    """


class RateLimitError(DownloadError):
    """Raised when the server answers 429 "too many requests".

    For a service with a daily quota this means "come back tomorrow", which
    the caller may want to treat as a pause and not as a failure.
    """


class Session(Protocol):
    """The one method of :class:`requests.Session` that the client uses.

    Declaring it as a *protocol* means that anything with a matching ``get``
    method is accepted. Tests use that to hand the client a fake session that
    returns prepared answers, so they run without touching the internet.
    """

    def get(self, url: str, **kwargs: Any) -> requests.Response: ...


def _retrying_session() -> requests.Session:
    """Create a ``requests`` session that retries temporary failures by itself.

    The retry policy: at most 3 attempts more, only for safe ``GET`` requests,
    only for status codes that mean "try again later" (429 and the 5xx server
    errors). Waits grow exponentially (``backoff_factor``), and if the server
    says how long to wait (the ``Retry-After`` header) we respect it, up to a
    minute: a service whose daily quota is over may ask for many hours.
    """
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        retry_after_max=60,
        raise_on_status=False,  # after the last attempt, hand us the response to inspect
    )
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    # Only https:// gets an adapter, so plain http:// has no route at all.
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


class HttpClient:
    """Downloads files from the internet while enforcing this module's rules.

    Typical use::

        client = HttpClient()
        content = client.get_bytes("https://football-data.co.uk/mmz4281/2526/I1.csv")

    Args:
        allowed_hosts: The sites the client may contact.
        min_interval: Minimum number of seconds between two requests to the
            same site. Tests set it to 0 to run fast.
        max_bytes: The largest response accepted, in bytes.
        session: Where requests are actually sent. Leave it empty to use a real
            internet connection; tests pass a fake one.
    """

    def __init__(
        self,
        allowed_hosts: Iterable[str] = DEFAULT_ALLOWED_HOSTS,
        *,
        min_interval: float = 1.0,
        max_bytes: int = MAX_RESPONSE_BYTES,
        session: Session | None = None,
    ) -> None:
        self.allowed_hosts = frozenset(host.lower() for host in allowed_hosts)
        self.min_interval = min_interval
        self.max_bytes = max_bytes
        self._session: Session | requests.Session = session or _retrying_session()
        # When we last contacted each host, to enforce ``min_interval``.
        self._last_request_at: dict[str, float] = {}

    def get_bytes(self, url: str, headers: Mapping[str, str] | None = None) -> bytes:
        """Download ``url`` and return its content as bytes.

        The method checks the address, waits its turn, sends the request and
        looks at the answer. If the answer is a redirect, it repeats the whole
        procedure with the new address (so the new address is checked as well),
        up to :data:`MAX_REDIRECTS` times.

        Args:
            url: The address to download.
            headers: Extra headers, such as the key of a service. They are
                sent only to the host of ``url``: if it redirects elsewhere,
                they stay behind, so a key never reaches another site.

        Raises:
            NotFoundError: The server answered 404.
            RateLimitError: The server answered 429, even after waiting.
            DownloadError: Any other failure: an address that breaks the rules,
                a network problem, an unexpected status code, too many
                redirects or a response that is too large.
        """
        original_url = url
        owner = (urlsplit(url).hostname or "").lower()
        for _ in range(MAX_REDIRECTS + 1):
            host = self._check_url(url)
            self._wait_turn(host)
            log.debug("GET %s", url)
            try:
                # allow_redirects=False: we follow redirects ourselves (below).
                # stream=True: the body is read in pieces, so we can stop as
                # soon as it exceeds the size limit.
                response = self._session.get(
                    url,
                    timeout=TIMEOUT_SECONDS,
                    allow_redirects=False,
                    stream=True,
                    headers=dict(headers or {}) if host == owner else {},
                )
            except requests.RequestException as exc:
                raise DownloadError(f"Request to {url} failed: {exc}") from exc

            # "with" makes sure the connection is released whatever happens.
            with response:
                if response.is_redirect:
                    # The new address may be relative ("/other/file.csv"):
                    # urljoin turns it into a full address based on the old one.
                    url = urljoin(url, response.headers["Location"])
                    continue
                if response.status_code == 404:
                    raise NotFoundError(f"Not found: {url}")
                if response.status_code == 429:
                    raise RateLimitError(f"Too many requests to {host}: {url}")
                if response.status_code != 200:
                    raise DownloadError(f"HTTP {response.status_code} from {url}")
                return self._read_limited(response, url)

        raise DownloadError(f"Too many redirects, starting from {original_url}")

    def _check_url(self, url: str) -> str:
        """Check ``url`` against the rules and return its host name.

        Three things are verified: the address uses HTTPS; it does not contain
        a user name or password (``https://user:pass@site/...``), which we never
        need and which would end up in logs; and its host is on the allowlist.
        The host is compared exactly, so a look-alike such as
        ``football-data.co.uk.evil.com`` does not pass.

        Raises:
            DownloadError: If any rule is broken.
        """
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https":
            raise DownloadError(f"Refusing non-HTTPS URL: {url}")
        if parts.username or parts.password:
            raise DownloadError(f"Refusing URL with embedded credentials: {url}")
        if host not in self.allowed_hosts:
            raise DownloadError(f"Refusing host {host!r}: not in the allowlist ({url})")
        return host

    def _wait_turn(self, host: str) -> None:
        """Pause, if needed, so that requests to ``host`` are ``min_interval`` seconds apart.

        ``time.monotonic()`` is a clock that only moves forward, so the
        computation stays correct even if the computer's clock is adjusted.
        """
        last = self._last_request_at.get(host)
        if last is not None:
            remaining = self.min_interval - (time.monotonic() - last)
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_at[host] = time.monotonic()

    def _read_limited(self, response: requests.Response, url: str) -> bytes:
        """Read the body of ``response``, refusing it if it exceeds ``max_bytes``.

        Two checks: first the size the server *declares* (the
        ``Content-Length`` header), which lets us refuse a huge file without
        reading it; then the size actually received, counted piece by piece,
        because a server may declare nothing or declare the wrong size.
        """
        declared = response.headers.get("Content-Length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_bytes:
            raise DownloadError(f"Response from {url} is too large ({declared} bytes)")

        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in response.iter_content(chunk_size=64 * 1024):
                total += len(chunk)
                if total > self.max_bytes:
                    raise DownloadError(f"Response from {url} exceeds {self.max_bytes} bytes")
                chunks.append(chunk)
        except requests.RequestException as exc:
            raise DownloadError(f"Reading the response from {url} failed: {exc}") from exc
        return b"".join(chunks)
