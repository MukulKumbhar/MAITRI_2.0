"""
Zero-dependency stdlib TCP Marionette JSON client and Headless Firefox launcher
for MAITRI 2.0 opaque-box E2E browser testing.

Empirically verified against Mozilla Firefox 160.0 (`--headless --marionette --no-remote`):
  - Handshake: {"applicationType": "gecko", "marionetteProtocol": 3}
  - Framing: <utf8_byte_length>:<json_payload>
  - Element actions (`ElementClick`, `ElementSendKeys`, `ElementClear`, `GetElementText`)
    take the raw UUID string (`elem[ELEMENT_KEY]`).
  - Firefox 160 uses `WebDriver:ElementSendKeys` (not `SendKeysToElement`).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf"
FIREFOX_BIN = os.environ.get("MAITRI_FIREFOX_BIN", "/usr/bin/firefox")

T = TypeVar("T")


class MarionetteError(RuntimeError):
    """Raised when Marionette returns an error tuple for a command."""

    def __init__(self, command: str, err: Any) -> None:
        self.command = command
        self.err = err
        super().__init__(f"Marionette error in {command}: {err}")


def alloc_free_port() -> int:
    """Allocate an ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def write_firefox_prefs(
    profile_dir: Path,
    marionette_port: int,
    allow_media: bool = True,
) -> None:
    """Write isolated Firefox prefs.js for headless Marionette testing."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    prefs: Dict[str, Any] = {
        "marionette.port": int(marionette_port),
        "marionette.log.level": "Warn",
        "toolkit.telemetry.enabled": False,
        "datareporting.healthreport.uploadEnabled": False,
        "browser.shell.checkDefaultBrowser": False,
        "browser.startup.homepage_override.mstone": "ignore",
        "browser.tabs.warnOnClose": False,
        "media.autoplay.default": 0,
        "media.autoplay.blocking_policy": 0,
        "media.volume_scale": "0.5",
        "media.navigator.streams.fake": True,
    }
    if allow_media:
        prefs["media.navigator.permission.disabled"] = True
    else:
        prefs["media.navigator.permission.disabled"] = False
        prefs["permissions.default.camera"] = 2
        prefs["permissions.default.microphone"] = 2

    lines = [
        f'user_pref({json.dumps(k)}, {json.dumps(v)});'
        for k, v in prefs.items()
    ]
    (profile_dir / "prefs.js").write_text("\n".join(lines) + "\n", encoding="utf-8")


class MarionetteClient:
    """Minimal length-prefixed TCP JSON client speaking Marionette protocol v3."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2828, timeout: float = 20.0) -> None:
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        self._msg_id = 0
        self.handshake = self._recv_packet()
        if not isinstance(self.handshake, dict) or self.handshake.get("marionetteProtocol") != 3:
            raise RuntimeError(f"Unexpected Marionette handshake: {self.handshake!r}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("Marionette socket closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _recv_packet(self) -> Any:
        while True:
            colon_idx = self._buf.find(b":")
            if colon_idx != -1:
                length = int(self._buf[:colon_idx].decode("ascii"))
                del self._buf[: colon_idx + 1]
                payload = self._recv_exact(length)
                return json.loads(payload.decode("utf-8"))
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("Marionette socket closed while reading length prefix")
            self._buf.extend(chunk)

    def cmd(self, name: str, params: Optional[Dict[str, Any]] = None) -> Any:
        self._msg_id += 1
        req_id = self._msg_id
        frame = json.dumps([0, req_id, name, params or {}]).encode("utf-8")
        packet = f"{len(frame)}:".encode("ascii") + frame
        self._sock.sendall(packet)
        while True:
            resp = self._recv_packet()
            if isinstance(resp, list) and len(resp) >= 4 and resp[0] == 1 and resp[1] == req_id:
                err, result = resp[2], resp[3]
                if err is not None:
                    raise MarionetteError(name, err)
                return result

    @staticmethod
    def unwrap_ref(res: Any) -> Dict[str, str]:
        if isinstance(res, dict):
            if "value" in res and isinstance(res["value"], dict) and ELEMENT_KEY in res["value"]:
                return res["value"]
            if ELEMENT_KEY in res:
                return res
        raise ValueError(f"Expected WebDriver element reference, got {res!r}")

    @staticmethod
    def unwrap_id(res: Any) -> str:
        return MarionetteClient.unwrap_ref(res)[ELEMENT_KEY]

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


class MarionetteSession:
    """
    Context manager launching an isolated headless Firefox Marionette browser
    with temp HOME and -profile inside pytest tmp_path.
    """

    def __init__(
        self,
        base_url: str,
        tmp_path: Path,
        allow_media: bool = True,
        start_path: Optional[str] = None,
        timeout: float = 25.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.tmp_path = Path(tmp_path)
        self.allow_media = allow_media
        self.start_path = start_path
        self.timeout = timeout

        suffix = uuid.uuid4().hex[:8]
        self.root_dir = self.tmp_path / f"ff_session_{suffix}"
        self.home_dir = self.root_dir / "home"
        self.profile_dir = self.root_dir / "profile"
        self.port = alloc_free_port()
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.client: Optional[MarionetteClient] = None
        self.session_id: Optional[str] = None

    def __enter__(self) -> "MarionetteSession":
        self.home_dir.mkdir(parents=True, exist_ok=True)
        write_firefox_prefs(self.profile_dir, self.port, allow_media=self.allow_media)

        env = os.environ.copy()
        env["HOME"] = str(self.home_dir)
        env["MOZ_HEADLESS"] = "1"
        env["MOZ_CRASHREPORTER_DISABLE"] = "1"
        env["MOZ_DISABLE_CONTENT_SANDBOX"] = env.get("MOZ_DISABLE_CONTENT_SANDBOX", "0")

        cmd = [
            FIREFOX_BIN,
            "--headless",
            "--marionette",
            "--no-remote",
            "-profile",
            str(self.profile_dir),
        ]
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + self.timeout
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                stderr_tail = ""
                if self.proc.stderr is not None:
                    try:
                        stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-500:]
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Firefox exited prematurely (rc={self.proc.returncode}): {stderr_tail}"
                )
            try:
                self.client = MarionetteClient("127.0.0.1", self.port, timeout=self.timeout)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(0.15)

        if self.client is None:
            self.__exit__(None, None, None)
            raise TimeoutError(f"Timed out connecting to Marionette on port {self.port}: {last_err}")

        session_res = self.client.cmd("WebDriver:NewSession", {"capabilities": {}})
        self.session_id = session_res.get("sessionId") if isinstance(session_res, dict) else None
        self.client.cmd(
            "WebDriver:SetTimeouts",
            {"script": 15000, "pageLoad": 20000, "implicit": 0},
        )

        if self.start_path is not None:
            self.navigate(self.start_path)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.client is not None:
            try:
                self.client.cmd("WebDriver:DeleteSession", {})
            except Exception:
                pass
            self.client.close()
            self.client = None

        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=3)
            except Exception:
                pass
            if self.proc.stderr is not None:
                try:
                    self.proc.stderr.close()
                except Exception:
                    pass
            self.proc = None

        shutil.rmtree(self.root_dir, ignore_errors=True)

    # ── WebDriver Operations ──────────────────────────────────────────────────

    def _c(self) -> MarionetteClient:
        if self.client is None:
            raise RuntimeError("MarionetteSession is not open")
        return self.client

    def navigate(self, url_or_path: str) -> None:
        target = (
            url_or_path
            if url_or_path.startswith("http://") or url_or_path.startswith("https://")
            else f"{self.base_url}{url_or_path if url_or_path.startswith('/') else '/' + url_or_path}"
        )
        self._c().cmd("WebDriver:Navigate", {"url": target})

    def current_url(self) -> str:
        res = self._c().cmd("WebDriver:GetCurrentURL", {})
        return str(res.get("value", "") if isinstance(res, dict) else res)

    def title(self) -> str:
        res = self._c().cmd("WebDriver:GetTitle", {})
        return str(res.get("value", "") if isinstance(res, dict) else res)

    def find_element(self, using: str, value: str) -> Dict[str, str]:
        res = self._c().cmd("WebDriver:FindElement", {"using": using, "value": value})
        return MarionetteClient.unwrap_ref(res)

    def find_elements(self, using: str, value: str) -> List[Dict[str, str]]:
        res = self._c().cmd("WebDriver:FindElements", {"using": using, "value": value})
        if isinstance(res, list):
            return [MarionetteClient.unwrap_ref(item) for item in res]
        if isinstance(res, dict) and isinstance(res.get("value"), list):
            return [MarionetteClient.unwrap_ref(item) for item in res["value"]]
        return []

    def click(self, elem_ref: Dict[str, str]) -> None:
        self._c().cmd("WebDriver:ElementClick", {"id": elem_ref[ELEMENT_KEY]})

    def send_keys(self, elem_ref: Dict[str, str], text: str) -> None:
        self._c().cmd("WebDriver:ElementSendKeys", {"id": elem_ref[ELEMENT_KEY], "text": text})

    def clear(self, elem_ref: Dict[str, str]) -> None:
        self._c().cmd("WebDriver:ElementClear", {"id": elem_ref[ELEMENT_KEY]})

    def get_text(self, elem_ref: Dict[str, str]) -> str:
        res = self._c().cmd("WebDriver:GetElementText", {"id": elem_ref[ELEMENT_KEY]})
        return str(res.get("value", "") if isinstance(res, dict) else res)

    def exec_js(self, script: str, *args: Any) -> Any:
        res = self._c().cmd(
            "WebDriver:ExecuteScript",
            {"script": script, "args": list(args)},
        )
        return res.get("value") if isinstance(res, dict) else res

    def exec_async_js(self, script: str, *args: Any) -> Any:
        res = self._c().cmd(
            "WebDriver:ExecuteAsyncScript",
            {"script": script, "args": list(args)},
        )
        return res.get("value") if isinstance(res, dict) else res

    def wait_until(
        self,
        predicate: Callable[[], T],
        timeout_s: float = 10.0,
        poll_s: float = 0.1,
        desc: str = "browser condition",
    ) -> T:
        deadline = time.monotonic() + timeout_s
        last_exc: Optional[Exception] = None
        while time.monotonic() < deadline:
            try:
                val = predicate()
                if val:
                    return val
            except Exception as exc:
                last_exc = exc
            time.sleep(poll_s)
        main_snippet = ""
        try:
            main_snippet = str(self.main_text())[:300]
        except Exception:
            pass
        raise AssertionError(
            f"Timed out after {timeout_s:.1f}s waiting for {desc}. "
            f"last_exc={last_exc!r}; main_snippet={main_snippet!r}"
        )

    # ── MAITRI Cockpit Helpers ────────────────────────────────────────────────

    def click_tab(self, label: str) -> None:
        btn = self.wait_until(
            lambda: self.find_element(
                "xpath",
                f"//nav[@aria-label='Operational Cockpit Views']//button[contains(., '{label}')]",
            ),
            timeout_s=8.0,
            desc=f"nav tab button '{label}'",
        )
        self.click(btn)

    def current_hash(self) -> str:
        return str(self.exec_js("return window.location.hash || '';") or "")

    def main_text(self) -> str:
        return str(self.exec_js("return document.querySelector('main')?.innerText || '';") or "")

    def body_text(self) -> str:
        return str(self.exec_js("return document.body?.innerText || '';") or "")

    def install_error_probes(self) -> None:
        self.exec_js(
            """
            if (!window.__e2e_installed) {
                window.__e2e_installed = true;
                window.__e2e_errors = [];
                window.addEventListener('error', (ev) => {
                    window.__e2e_errors.push('window.error: ' + (ev.message || ev.type));
                });
                window.addEventListener('unhandledrejection', (ev) => {
                    window.__e2e_errors.push('unhandledrejection: ' + String(ev.reason));
                });
            }
            """
        )

    def get_errors(self) -> List[str]:
        res = self.exec_js("return window.__e2e_errors || [];")
        return list(res) if isinstance(res, list) else []
