"""Outbound webhook channel checks (SPEC §8.4, §16 Q-33 and Q-34).

Channels are http(s) URLs only. The control plane checks them when a monitor
or subscription is written, and the sender checks them again and connects to
the addresses it checked, so a name that changes between check and connect
cannot redirect a delivery.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterable

import httpx

from hfao.config import HFAOConfig

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address

_NAT64 = ipaddress.ip_network("64:ff9b::/96")

# Refused even with HFAO_WEBHOOK_ALLOW_PRIVATE. Link-local, multicast,
# reserved and unspecified addresses are recognised by ``ipaddress`` itself.
_ALWAYS_BLOCKED = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",  # "this network"; reaches the local host on some systems
        "100.100.100.200/32",  # Alibaba Cloud metadata
        "168.63.129.16/32",  # Azure host agent
        "192.0.0.192/32",  # Oracle Cloud metadata
        "64:ff9b:1::/48",  # local-use NAT64: hides an unknown IPv4 address
        "2001::/32",  # Teredo: hides an IPv4 address
        "fd00:ec2::/32",  # AWS metadata and link-local services over IPv6
        "fd20:ce::254/128",  # Google Cloud metadata over IPv6
        "fec0::/10",  # deprecated site-local
    )
)

# Metadata names that may not resolve where the channel is created.
_METADATA_HOSTS = frozenset(
    {"metadata.google.internal", "metadata.goog", "instance-data.ec2.internal"}
)

_BLOCKED = "blocked destination address"
_PRIVATE = "private destination address (set HFAO_WEBHOOK_ALLOW_PRIVATE=true to allow)"


class ChannelError(ValueError):
    """The channel is not an http(s) URL or its destination is not allowed."""


def parse_channel(channel: str) -> httpx.URL:
    """Parse an absolute http(s) URL with the parser that also sends it."""
    try:
        url = httpx.URL(channel)
    except (httpx.InvalidURL, UnicodeError) as exc:
        raise ChannelError("unsupported channel") from exc
    if url.scheme not in ("http", "https") or not url.host:
        raise ChannelError("unsupported channel")
    return url


def resolve_channel(url: httpx.URL) -> list[str]:
    """Resolve ``url`` and return its addresses, all of them allowed.

    Raises :class:`ChannelError` if any address is refused, and ``OSError`` or
    ``UnicodeError`` if the name does not resolve. ``getaddrinfo`` also reads
    decimal, octal, hex and short IPv4 forms, so those are checked as the
    address they stand for.
    """
    host = url.raw_host.decode("ascii").rstrip(".")
    if host in _METADATA_HOSTS:
        raise ChannelError(_BLOCKED)
    allow_private = HFAOConfig.from_env().webhook_allow_private
    infos = socket.getaddrinfo(host, url.port, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    for address in addresses:
        _check_address(ipaddress.ip_address(address), allow_private=allow_private)
    return addresses


def validate_channels(channels: Iterable[str]) -> None:
    """Refuse channels that could never be delivered to.

    A name that does not resolve is accepted: writing a monitor must not
    depend on DNS, and every delivery repeats the check.
    """
    for channel in channels:
        try:
            url = parse_channel(channel)
        except ChannelError as exc:
            raise ChannelError(
                f"unsupported channel {channel!r}: expected an http(s) webhook URL"
            ) from exc
        try:
            resolve_channel(url)
        except ChannelError as exc:
            raise ChannelError(f"channel {channel!r}: {exc}") from exc
        except (OSError, UnicodeError):
            continue


def _check_address(address: _Address, *, allow_private: bool) -> None:
    if isinstance(address, ipaddress.IPv6Address):
        embedded = address.ipv4_mapped or address.sixtofour
        if address in _NAT64:
            embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if embedded is not None:
            address = embedded
    # ``::1`` is also "reserved" to ipaddress, so loopback comes first.
    if not address.is_loopback and (
        address.is_link_local
        or address.is_unspecified
        or address.is_multicast
        or address.is_reserved
        or any(address in net for net in _ALWAYS_BLOCKED)
    ):
        raise ChannelError(_BLOCKED)
    # Not global: loopback, RFC 1918, CGNAT, unique-local and the like.
    if not address.is_global and not allow_private:
        raise ChannelError(_PRIVATE)


__all__ = ["ChannelError", "parse_channel", "resolve_channel", "validate_channels"]
