"""Alert manager with debounce, hysteresis, rate limiting and pluggable channels."""
from __future__ import annotations

import json
import smtplib
import time
import urllib.request
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Callable


@dataclass
class AlertConfig:
    alert_threshold: float = 0.0
    clear_threshold: float = 0.0
    consecutive_hits: int = 3
    consecutive_clears: int = 2
    cooldown_seconds: float = 3600.0
    output_jsonl: str | None = "data/alerts.jsonl"
    webhook_url: str | None = None
    smtp: dict | None = None

    def __post_init__(self) -> None:
        if self.clear_threshold > self.alert_threshold:
            raise ValueError("clear_threshold must be <= alert_threshold")


@dataclass
class _EngineState:
    hits: int = 0
    clears: int = 0
    active: bool = False
    last_alert_ts: float = -1e18


@dataclass
class AlertManager:
    config: AlertConfig
    clock: Callable[[], float] = time.time
    channels: list[Callable[[dict], None]] = field(default_factory=list)
    states: dict[str, _EngineState] = field(default_factory=dict)

    def _state(self, engine_id: str) -> _EngineState:
        return self.states.setdefault(engine_id, _EngineState())

    def process(self, engine_id: str, score: float, timestamp: float | None = None) -> list[dict]:
        ts = self.clock() if timestamp is None else timestamp
        st = self._state(engine_id)
        cfg = self.config
        events: list[dict] = []

        if score >= cfg.alert_threshold:
            st.hits += 1
            st.clears = 0
        elif score <= cfg.clear_threshold:
            st.clears += 1
            st.hits = 0
        else:
            st.hits = 0

        if (
            not st.active
            and st.hits >= cfg.consecutive_hits
            and ts - st.last_alert_ts >= cfg.cooldown_seconds
        ):
            st.active = True
            st.last_alert_ts = ts
            events.append({"event": "alert", "engine_id": engine_id, "score": score, "timestamp": ts})
        if st.active and st.clears >= cfg.consecutive_clears:
            st.active = False
            events.append({"event": "clear", "engine_id": engine_id, "score": score, "timestamp": ts})

        for event in events:
            self._emit(event)
        return events

    def _emit(self, event: dict) -> None:
        cfg = self.config
        if cfg.output_jsonl:
            path = Path(cfg.output_jsonl)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
        if cfg.webhook_url:
            self._send_webhook(cfg.webhook_url, event)
        if cfg.smtp:
            self._send_email(cfg.smtp, event)
        for channel in self.channels:
            channel(event)

    @staticmethod
    def _send_webhook(url: str, event: dict) -> None:
        payload = json.dumps({"text": f"[{event['event'].upper()}] engine {event['engine_id']} "
                                      f"score={event['score']:.2f}"}).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception:
            pass

    @staticmethod
    def _send_email(smtp_cfg: dict, event: dict) -> None:
        msg = EmailMessage()
        msg["Subject"] = f"JEPA {event['event']} engine {event['engine_id']}"
        msg["From"] = smtp_cfg["sender"]
        msg["To"] = smtp_cfg["recipient"]
        msg.set_content(json.dumps(event, indent=2))
        try:
            with smtplib.SMTP(smtp_cfg["host"], smtp_cfg.get("port", 587), timeout=5) as server:
                if smtp_cfg.get("tls", True):
                    server.starttls()
                if smtp_cfg.get("username"):
                    server.login(smtp_cfg["username"], smtp_cfg["password"])
                server.send_message(msg)
        except Exception:
            pass
