"""Parse public video identities and request bounded metadata from official providers."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlsplit

import requests

SOCIAL_DOWNLOAD_DEADLINE_SECONDS = 90
YOUTUBE_DOWNLOAD_DEADLINE_SECONDS = 300
SHORT_VIDEO_SECONDS = 600
YOUTUBE_MAX_SECONDS = 3600
UPLOAD_DETECTION_SECONDS = 600
PROVIDERS = {
    "X": "https://publish.twitter.com/oembed",
    "Facebook": "https://graph.facebook.com/v27.0/oembed_video",
    "TikTok": "https://www.tiktok.com/oembed",
    "YouTube": "https://www.youtube.com/oembed",
}


def download_deadline_seconds(platform: str) -> int:
    return YOUTUBE_DOWNLOAD_DEADLINE_SECONDS if platform == "YouTube" else SOCIAL_DOWNLOAD_DEADLINE_SECONDS


class _EmbedCaption(HTMLParser):
    """Read only text inside a provider-supplied blockquote paragraph."""

    def __init__(self):
        super().__init__()
        self.quoted = self.paragraph = False
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "blockquote":
            self.quoted = True
        if self.quoted and tag == "p":
            self.paragraph = True

    def handle_endtag(self, tag):
        if tag == "blockquote":
            self.quoted = self.paragraph = False
        if tag == "p":
            self.paragraph = False

    def handle_data(self, data):
        if self.quoted and self.paragraph:
            self.text.append(data)


def identify(value: str) -> tuple[str, str]:
    if len(value) > 2048 or any(ord(c) < 33 or c in "\\\x7f" for c in value):
        raise ValueError("Invalid public video URL")
    p = urlsplit(value)
    if (
        p.scheme != "https"
        or p.username is not None
        or p.password is not None
        or p.port is not None
    ):
        raise ValueError("Use an HTTPS video link without credentials or a port")
    host = p.hostname or ""
    path = p.path.rstrip("/")
    if path.startswith("/%40"):
        path = "/@" + path[4:]
    if host in {"x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}:
        post = re.fullmatch(
            r"/(i/web|[A-Za-z0-9_]{1,15})/status/([1-9][0-9]{0,19})(/video/[1-4])?", path
        )
        if post:
            handle, status, video = post.groups()
            return "X", f"https://x.com/{handle}/status/{status}{video or ''}"
    if host in {"www.youtube.com", "youtube.com", "m.youtube.com", "youtu.be"}:
        vid = path[1:] if host == "youtu.be" else ""
        if path == "/watch":
            vid = parse_qs(p.query).get("v", [""])[0]
        elif path.startswith(("/shorts/", "/live/")) and len(path.split("/")) == 3:
            vid = path.split("/")[-1]
        if re.fullmatch(r"[a-zA-Z0-9_-]{11}", vid):
            return "YouTube", "https://www.youtube.com/watch?v=" + vid
    if host in {
        "www.facebook.com",
        "facebook.com",
        "m.facebook.com",
        "web.facebook.com",
        "fb.watch",
    }:
        if host == "fb.watch" and re.fullmatch(r"/[\w-]+", path):
            return "Facebook", "https://fb.watch" + path + "/"
        if host != "fb.watch":
            if re.fullmatch(
                r"/(?:share/[rv]/[a-zA-Z0-9]+|reels?/\d+|[\w.%-]+/videos/\d+)", path
            ):
                return "Facebook", "https://www.facebook.com" + path + "/"
            vid = parse_qs(p.query).get("v", [""])[0]
            if path == "/watch" and re.fullmatch(r"\d+", vid):
                return "Facebook", "https://www.facebook.com/watch/?v=" + vid
    if host in {
        "www.tiktok.com",
        "tiktok.com",
        "m.tiktok.com",
        "vm.tiktok.com",
        "vt.tiktok.com",
    }:
        if re.fullmatch(r"/@[\w.-]+/video/\d+", path):
            return "TikTok", "https://www.tiktok.com" + path
        if host in {"vm.tiktok.com", "vt.tiktok.com"} and re.fullmatch(
            r"/[a-zA-Z0-9]+", path
        ):
            return "TikTok", f"https://{host}{path}/"
        if host == "www.tiktok.com" and re.fullmatch(r"/t/[a-zA-Z0-9]+", path):
            return "TikTok", "https://www.tiktok.com" + path + "/"
    raise ValueError("Expected a public Facebook video, TikTok video, X (Twitter) post or YouTube link")


def metadata(url: str) -> dict:
    platform, canonical = identify(url)
    if platform == "X":
        canonical = canonical.replace("https://x.com/", "https://twitter.com/").split("/video/")[0]
    # Only provider constants become network destinations. Never fetch submitted URLs,
    # returned thumbnail URLs, redirects or HTML supplied in an embed response.
    try:
        with requests.get(
            PROVIDERS[platform],
            params={"url": canonical, "format": "json"},
            timeout=(3, 5),
            allow_redirects=False,
            stream=True,
        ) as r:
            status = r.status_code
            if status != 200:
                reason = {
                    401: "authentication_required",
                    403: "access_denied",
                    404: "provider_not_found",
                    429: "rate_limited",
                }.get(status, "provider_http_error")
                return {"status": reason, "http_status": status}
            raw = bytearray()
            for chunk in r.iter_content(8192):
                raw.extend(chunk)
                if len(raw) > 65536:
                    return {"status": "response_too_large", "http_status": status}
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not obj.get("html"):
                return {"status": "unexpected_response", "http_status": status}
            caption = _EmbedCaption()
            if platform in {"Facebook", "X"} and isinstance(obj["html"], str):
                caption.feed(obj["html"])
            return {
                "status": "preview_only",
                "http_status": status,
                "title": str(obj.get("title") or "")[:1500],
                "caption": " ".join(" ".join(caption.text).split())[:4000],
            }
    except (requests.RequestException, ValueError) as exc:
        return {
            "status": "network_error"
            if isinstance(exc, requests.RequestException)
            else "invalid_metadata",
            "error_type": type(exc).__name__,
        }


def facebook_video_id(url):
    """Extract the numeric Facebook object ID from a supported permalink."""
    platform, canonical = identify(url)
    if platform != "Facebook":
        return None
    parts = urlsplit(canonical)
    if parts.path.rstrip("/") == "/watch":
        return parse_qs(parts.query)["v"][0]
    match = re.fullmatch(r"/(?:reels?|[\w.%-]+/videos)/([0-9]+)/?", parts.path)
    return match[1] if match else None


def resolve_share(url):
    """Follow up to three same-provider video redirects, validating each hop before I/O."""
    platform, current = identify(url)
    for _ in range(3):
        parts = urlsplit(current)
        short = parts.hostname in {"vt.tiktok.com", "vm.tiktok.com", "fb.watch"}
        if not short and not parts.path.startswith(("/share/", "/t/")):
            break
        try:
            with requests.head(
                current, timeout=(2, 3), allow_redirects=False
            ) as response:
                if response.status_code not in {301, 302, 303, 307, 308}:
                    break
                following_platform, following = identify(
                    urljoin(current, response.headers["Location"])
                )
                if following_platform != platform or current == following:
                    break
                current = following
        except (KeyError, ValueError, requests.RequestException):
            break
    return current
