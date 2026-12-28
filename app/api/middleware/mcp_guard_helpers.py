"""Pure ASGI header, host/origin pattern, client IP, and JSON error helpers for /mcp middlewares."""

import ipaddress
import json
from urllib.parse import urlsplit

from starlette.types import Scope, Send

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def is_mcp_path(path: str) -> bool:
    return path == "/mcp" or path.startswith("/mcp/")


def get_header_values(headers: list[tuple[bytes, bytes]], target_name: bytes) -> list[str]:
    return [value.decode("latin-1").strip() for name, value in headers if name.lower() == target_name]


async def send_json_error(
    send: Send,
    status_code: int,
    detail: str,
    *,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps({"detail": detail}, separators=(",", ":")).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status_code, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


def extract_host_without_port(host_value: str) -> str:
    lowered = host_value.strip().lower()
    if not lowered:
        return ""
    if lowered.startswith("["):
        end_bracket = lowered.find("]")
        return lowered[: end_bracket + 1] if end_bracket != -1 else lowered
    return lowered.split(":", 1)[0]


def _parse_port(raw_port: str) -> int | None:
    if not raw_port or not raw_port.isascii() or not raw_port.isdigit():
        return None
    port = int(raw_port)
    return port if 1 <= port <= 65535 else None


def _parse_host_and_port(host_value: str) -> tuple[str, int | None] | None:
    lowered = host_value.strip().lower()
    if not lowered or "@" in lowered or any(ch.isspace() for ch in lowered):
        return None
    if lowered.startswith("["):
        end_bracket = lowered.find("]")
        if end_bracket <= 1:
            return None
        host_part = lowered[: end_bracket + 1]
        rest = lowered[end_bracket + 1 :]
        if not rest:
            return host_part, None
        if not rest.startswith(":"):
            return None
        port = _parse_port(rest[1:])
        return (host_part, port) if port is not None else None
    if "]" in lowered:
        return None
    if ":" in lowered:
        host_part, port_str = lowered.split(":", 1)
        if not host_part or ":" in port_str:
            return None
        port = _parse_port(port_str)
        return (host_part, port) if port is not None else None
    return lowered, None


def host_matches_pattern(host_value: str, pattern: str) -> bool:
    cleaned_pattern = pattern.strip().lower()
    if not cleaned_pattern:
        return False
    parsed_host = _parse_host_and_port(host_value)
    if parsed_host is None:
        return False
    host_part, port = parsed_host
    if cleaned_pattern == "*":
        return True
    if cleaned_pattern.endswith(":*"):
        expected_host = cleaned_pattern[:-2]
        return host_part == expected_host
    parsed_pattern = _parse_host_and_port(cleaned_pattern)
    if parsed_pattern is None:
        return False
    pat_host, pat_port = parsed_pattern
    if pat_port is not None:
        return host_part == pat_host and port == pat_port
    return host_part == pat_host


def origin_matches_pattern(origin_value: str, pattern: str) -> bool:
    cleaned_pattern = pattern.strip().lower().rstrip("/")
    cleaned_origin = origin_value.strip().lower().rstrip("/")
    if not cleaned_pattern or not cleaned_origin:
        return False
    if cleaned_pattern == "*":
        return True
    if cleaned_pattern.endswith(":*"):
        prefix = cleaned_pattern[:-2]
        try:
            parsed_pat = urlsplit(prefix)
            parsed_org = urlsplit(cleaned_origin)
        except ValueError:
            return False
        if not parsed_pat.scheme or not parsed_pat.hostname:
            return False
        if parsed_org.username is not None or parsed_org.password is not None or "@" in parsed_org.netloc:
            return False
        if _parse_host_and_port(parsed_org.netloc) is None:
            return False
        return (
            parsed_org.scheme == parsed_pat.scheme
            and parsed_org.hostname == parsed_pat.hostname
            and parsed_org.path == ""
            and parsed_org.query == ""
            and parsed_org.fragment == ""
        )
    return cleaned_origin == cleaned_pattern


def parse_csv_list(raw: str) -> tuple[str, ...]:
    return tuple(entry.strip() for entry in raw.split(",") if entry.strip())


def parse_trusted_proxy_networks(raw: str) -> tuple[IPNetwork, ...]:
    networks: list[IPNetwork] = []
    for token in parse_csv_list(raw):
        try:
            networks.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def _unwrap_ipv4_mapped(addr: IPAddress) -> IPAddress:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def parse_valid_ip(candidate: str) -> str | None:
    try:
        return str(_unwrap_ipv4_mapped(ipaddress.ip_address(candidate)))
    except ValueError:
        return None


def ip_in_networks(ip_str: str, networks: tuple[IPNetwork, ...]) -> bool:
    if not networks:
        return False
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    unwrapped = _unwrap_ipv4_mapped(addr)
    if unwrapped != addr:
        return any(addr in net or unwrapped in net for net in networks)
    return any(addr in net for net in networks)


def _extract_ip_from_xff(
    headers: list[tuple[bytes, bytes]],
    trusted_proxies: tuple[IPNetwork, ...],
) -> tuple[str | None, str | None]:
    xff_values = get_header_values(headers, b"x-forwarded-for")
    if not xff_values:
        return None, None
    joined = ",".join(xff_values)
    candidates = [part.strip() for part in joined.split(",") if part.strip()]
    fallback_valid: str | None = None
    for candidate in reversed(candidates):
        normalized = parse_valid_ip(candidate)
        if normalized is None:
            continue
        fallback_valid = normalized
        if not ip_in_networks(normalized, trusted_proxies):
            return normalized, fallback_valid
    return None, fallback_valid


def _extract_cf_connecting_ip(headers: list[tuple[bytes, bytes]]) -> str | None:
    cf_values = get_header_values(headers, b"cf-connecting-ip")
    if len(cf_values) != 1:
        return None
    return parse_valid_ip(cf_values[0])


def extract_client_ip(scope: Scope, trusted_proxies: tuple[IPNetwork, ...]) -> str:
    client = scope.get("client")
    raw_peer_ip = str(client[0]).strip() if isinstance(client, (tuple, list)) and client else ""
    peer_ip = raw_peer_ip or "unknown"
    normalized_peer_ip = parse_valid_ip(raw_peer_ip) or peer_ip
    if not trusted_proxies or not ip_in_networks(raw_peer_ip, trusted_proxies):
        return normalized_peer_ip

    headers = list(scope.get("headers", []))
    untrusted_xff, fallback_valid_xff = _extract_ip_from_xff(headers, trusted_proxies)
    if untrusted_xff is not None:
        return untrusted_xff

    cf_ip = _extract_cf_connecting_ip(headers)
    if cf_ip is not None:
        return cf_ip

    return fallback_valid_xff if fallback_valid_xff is not None else normalized_peer_ip
