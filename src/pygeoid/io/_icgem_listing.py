"""Reconcile offline anchor listings with exact pinned static identities."""

from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from ._icgem_selection import _select_icgem


class _Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = [v for k, v in attrs if k == "href"]
            if len(href) == 1 and href[0] and href[0].strip():
                self.links.append(href[0])


def _origin(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.port == 0
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("Expected an explicit HTTP(S) source URL")
    return (
        parts.scheme,
        parts.hostname,
        parts.port or (443 if parts.scheme == "https" else 80),
    )


def _reconcile_listing(
    html,
    *,
    source_url,
    entries,
    model,
    edition,
    representation,
    member=None,
    provider=None,
):
    """Return a pinned Dataset and member only for one exact same-origin anchor."""
    origin = _origin(source_url)
    selected, member = _select_icgem(
        entries,
        model=model,
        edition=edition,
        representation=representation,
        member=member,
        provider=provider,
    )
    approved = selected.file.url
    if _origin(approved) != origin:
        raise ValueError("Untrusted pinned link origin")
    parser = _Links()
    parser.feed(html)
    parser.close()
    matches = sum(urljoin(source_url, href) == approved for href in parser.links)
    if matches != 1:
        raise ValueError("Expected one exact approved listing link")
    return selected, member
