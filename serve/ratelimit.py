"""Per-visitor request limits for the public demo (sliding windows, in memory).

Behind the cloudflared tunnel every request reaches the server from the same address, so the visitor is identified by
the `CF-Connecting-IP` header Cloudflare adds. The server only listens on localhost, so a request without that header
comes from this machine (the owner) and is not limited.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

Rule = Tuple[int, float]  # (max requests, window in seconds)


def client_ip(headers: Dict[str, str]) -> Optional[str]:
    """The visitor's IP from Cloudflare, or None for a local request."""
    ip = headers.get("cf-connecting-ip")
    return ip.strip() if ip else None


VISITOR_HEADERS = {"ip": "cf-connecting-ip", "country": "cf-ipcountry", "region": "cf-region", "city": "cf-ipcity"}


def visitor(headers: Dict[str, str]) -> Dict[str, str]:
    """IP and IP-based location from Cloudflare's headers (region/city need "Add visitor location headers"); empty if local."""
    return {k: headers[h].strip() for k, h in VISITOR_HEADERS.items() if headers.get(h, "").strip()}


def fmt_wait(seconds: float) -> str:
    seconds = max(1, int(seconds + 0.999))
    if seconds < 60:
        return f"{seconds} giây"
    if seconds < 3600:
        return f"{(seconds + 59) // 60} phút"
    return f"{seconds // 3600} giờ {(seconds % 3600 + 59) // 60} phút"


class RateLimiter:
    def __init__(self, per_ip: List[Rule], total: List[Rule], max_ips: int = 20000,
                 clock: Callable[[], float] = time.monotonic):
        self.per_ip, self.total, self.max_ips, self.clock = per_ip, total, max_ips, clock
        self.hits: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self.all_hits: Deque[float] = deque()
        self.lock = threading.Lock()
        self.longest = max([w for _, w in per_ip + total] or [0])

    @staticmethod
    def _wait(q: Deque[float], rules: List[Rule], now: float) -> float:
        """Seconds until one more request fits every rule (0 if it fits now)."""
        wait = 0.0
        for limit, window in rules:
            inside = [t for t in q if t > now - window]
            if len(inside) >= limit:
                wait = max(wait, inside[-limit] + window - now)
        return wait

    def _remaining(self, q: Deque[float], now: float) -> Optional[Tuple[int, float]]:
        """(requests left, window) for the tightest per-IP rule."""
        best = None
        for limit, window in self.per_ip:
            left = limit - sum(1 for t in q if t > now - window)
            if best is None or left < best[0]:
                best = (left, window)
        return best

    def hit(self, ip: Optional[str]) -> Tuple[bool, float, str, Optional[Tuple[int, float]]]:
        """Record a request if allowed -> (allowed, retry_after seconds, Vietnamese message, (left, window))."""
        if ip is None:
            return True, 0.0, "", None
        now = self.clock()
        with self.lock:
            while self.all_hits and self.all_hits[0] <= now - self.longest:
                self.all_hits.popleft()
            q = self.hits.pop(ip, None) or deque()
            while q and q[0] <= now - self.longest:
                q.popleft()
            self.hits[ip] = q  # most recently seen last
            while len(self.hits) > self.max_ips:
                self.hits.popitem(last=False)
            mine = self._wait(q, self.per_ip, now)
            if mine > 0:
                return False, mine, f"Bạn đã hỏi nhiều quá rồi 😅 Mỗi người được hỏi giới hạn để GPU còn chỗ cho người khác; thử lại sau {fmt_wait(mine)} nhé.", self._remaining(q, now)
            everyone = self._wait(self.all_hits, self.total, now)
            if everyone > 0:
                return False, everyone, f"Demo đã dùng hết lượt hỏi chung hôm nay; thử lại sau {fmt_wait(everyone)} nhé.", self._remaining(q, now)
            q.append(now)
            self.all_hits.append(now)
            return True, 0.0, "", self._remaining(q, now)

    def status(self, ip: Optional[str]) -> Optional[Dict[str, float]]:
        if ip is None:
            return None
        now = self.clock()
        with self.lock:
            left = self._remaining(self.hits.get(ip, deque()), now)
        return {"left": left[0], "window_seconds": left[1]} if left else None


def parse_rules(spec: str) -> List[Rule]:
    """'20/10m,100/1d' -> [(20, 600), (100, 86400)]; '' or 'none' -> []."""
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    rules = []
    for part in filter(None, (x.strip() for x in spec.split(","))):
        if part == "none":
            continue
        n, _, w = part.partition("/")
        rules.append((int(n), float(w[:-1]) * units[w[-1]] if w[-1] in units else float(w)))
    return rules
