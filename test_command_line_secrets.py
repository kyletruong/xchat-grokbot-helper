"""Command-line exposure of encrypt and Juicebox secrets.

Other local accounts can read a process command line (`/proc/<pid>/cmdline` is
world-readable on a default Linux procfs). The helper already keeps the same
kind of material in owner-only files. These tests are the security spec: they
fail while `encrypt` and `--juicebox` still take secrets from the command line,
and they pass once a working encrypt or unlock no longer does.

`encrypt` is given the message and the conversation key on every non-argv
channel at once, and may honor any one of them:

- a JSON object on stdin with ``conversation_id``, ``text``,
  ``conversation_key_b64`` (or ``conversation_key``), and
  ``conversation_key_version``
- ``XCHAT_MESSAGE_TEXT``, ``XCHAT_CONVERSATION_KEY_B64``, and
  ``XCHAT_CONVERSATION_KEY_VERSION``
- a mode-0600 file whose path is ``XCHAT_ENCRYPT_INPUT``, holding that JSON

The conversation id may also be the encrypt command's positional argument. It
is not secret. The message text and the conversation key must not be.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import chat_xdk

import xchat_lite
from test_xchat_lite import (
    SENDER_ID,
    VECTORS,
    _message_event,
    encrypted_thread,
    mcp_key,
)

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT / "xchat_lite.py"
USER_ID = SENDER_ID
CONVERSATION_ID = "1111:2222"
KEY_VERSION = "1001"
# Placeholders. These are not credentials; they only have to be recognizable
# in a command line and, for the conversation key, the length the SDK encrypts with.
MESSAGE = "outgoing-plaintext-sentinel"
ARGV_MESSAGE = "argv-plaintext-sentinel"
JUICEBOX_TOKEN = "juicebox-token-sentinel"
PIN = "test-pin"


def _placeholder_key() -> str:
    return base64.b64encode(b"\x11" * 32).decode()


def _saved_key(home: Path) -> Path:
    directory = home / "xchat-grokbot-helper"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "saved-key.json"
    path.write_text(
        json.dumps(
            {
                "format": 1,
                "user_id": USER_ID,
                "key_version": "1",
                "private_keys": VECTORS["private_keys"],
            }
        ),
        encoding="utf-8",
    )
    os.chmod(directory, 0o700)
    os.chmod(path, 0o600)
    return path


def _encrypt_body(message: str, key_b64: str, version: str = KEY_VERSION) -> dict[str, str]:
    return {
        "conversation_id": CONVERSATION_ID,
        "text": message,
        "conversation_key_b64": key_b64,
        "conversation_key": key_b64,
        "conversation_key_version": version,
    }


def _juicebox_config(token: str = JUICEBOX_TOKEN) -> str:
    return json.dumps(
        {
            "max_guess_count": 5,
            "token_map": [
                {
                    "key": "11" * 16,
                    "value": {"address": "https://realm.example/", "token": token},
                }
            ],
        }
    )


def _capture_cmdline(proc: subprocess.Popen[str]) -> tuple[int | None, bytes]:
    """The command line as soon as the process exists, and that file's mode."""
    mode: int | None = None
    data = b""
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        path = Path(f"/proc/{proc.pid}/cmdline")
        try:
            data = path.read_bytes()
            mode = stat.S_IMODE(path.stat().st_mode)
            if data:
                return mode, data
        except FileNotFoundError:
            break
        if proc.poll() is not None:
            break
        time.sleep(0.01)
    return mode, data


def _run(
    args: list[str],
    *,
    home: Path,
    stdin: str = "",
    env_extra: dict[str, str] | None = None,
    saved_key: bool = True,
) -> tuple[int, str, str, int | None, bytes]:
    if saved_key:
        _saved_key(home)
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(home)
    env["XDG_CACHE_HOME"] = str(home)
    env["CHAT_XDK_API_BASE_URL"] = "http://127.0.0.1:9"
    env.pop("CHAT_PIN", None)
    env.pop("XCHAT_JUICEBOX_JSON", None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    mode, cmdline = _capture_cmdline(proc)
    try:
        out, err = proc.communicate(stdin, timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        raise
    return proc.returncode or 0, out, err, mode, cmdline


def _opened_text(payload: dict[str, str], key_b64: str, version: str) -> str | None:
    """Plaintext of an encrypt result opened under this conversation key, if it opens."""
    try:
        event = _message_event(
            base64.b64decode(payload["encoded_message_create_event"]),
            SENDER_ID,
            CONVERSATION_ID,
            event_id=payload.get("message_id") or None,
        )
        chat = chat_xdk.Chat()
        chat.import_keys(
            chat_xdk.ImportKeysParams(
                base64.b64decode(VECTORS["private_keys"]),
                signing_key_version="1",
            )
        )
        chat.set_reject_unverified(False)
        result = chat.decrypt_event(
            chat_xdk.DecryptEventParams(event, {version: base64.b64decode(key_b64)})
        )
    except (KeyError, ValueError, chat_xdk.ChatXdkError):
        return None
    content = result.get("content") or {}
    text = content.get("text")
    return text if isinstance(text, str) else None


def _conversation_key_b64(value: object, name: str = "") -> str | None:
    """A 32-byte key carried as base64, preferring a conversation-key field."""
    preferred: list[str] = []
    other: list[str] = []

    def walk(item: object, field: str) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                walk(child, key)
        elif isinstance(item, list):
            for child in item:
                walk(child, field)
        elif isinstance(item, str):
            try:
                raw = base64.b64decode(item, validate=True)
            except (ValueError, binascii.Error):
                return
            if len(raw) == 32:
                (preferred if "conversation_key" in field else other).append(item)

    walk(value, name)
    return (preferred or other or [None])[0]


class CommandLineSecretTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)

    def assert_world_readable_cmdline_hides(self, mode: int | None, cmdline: bytes, *secrets: str) -> None:
        self.assertIsNotNone(mode)
        assert mode is not None
        self.assertTrue(
            mode & stat.S_IROTH,
            "process command line mode does not grant read to other users",
        )
        visible = cmdline.decode("utf-8", "surrogateescape")
        for secret in secrets:
            self.assertEqual(visible.find(secret), -1, "secret material is on the process command line")

    def test_encrypt_keeps_the_message_and_conversation_key_out_of_the_command_line(self) -> None:
        key = VECTORS["conversation_key"]
        body = _encrypt_body(MESSAGE, key)
        secret_file = self.home / "encrypt-input.json"
        secret_file.write_text(json.dumps(body), encoding="utf-8")
        os.chmod(secret_file, 0o600)
        code, out, err, mode, cmdline = _run(
            ["--user-id", USER_ID, "--key-version", "1", "encrypt", CONVERSATION_ID],
            home=self.home,
            stdin=json.dumps(body),
            env_extra={
                "XCHAT_MESSAGE_TEXT": MESSAGE,
                "XCHAT_CONVERSATION_KEY_B64": key,
                "XCHAT_CONVERSATION_KEY_VERSION": KEY_VERSION,
                "XCHAT_ENCRYPT_INPUT": str(secret_file),
            },
        )
        self.assertEqual(code, 0, err or out)
        payload = json.loads(out)
        self.assertEqual(_opened_text(payload, key, KEY_VERSION), MESSAGE)
        self.assert_world_readable_cmdline_hides(mode, cmdline, MESSAGE, key, VECTORS["private_keys"])
        key_file = self.home / "xchat-grokbot-helper" / "saved-key.json"
        self.assertEqual(stat.S_IMODE(key_file.stat().st_mode) & 0o077, 0)

    def test_encrypt_does_not_use_a_message_or_key_supplied_on_the_command_line(self) -> None:
        argv_key = _placeholder_key()
        stdin_key = VECTORS["conversation_key"]
        code, out, err, mode, cmdline = _run(
            [
                "--user-id",
                USER_ID,
                "--key-version",
                "1",
                "encrypt",
                CONVERSATION_ID,
                ARGV_MESSAGE,
                "--conversation-key-b64",
                argv_key,
                "--conversation-key-version",
                KEY_VERSION,
            ],
            home=self.home,
            stdin=json.dumps(_encrypt_body(MESSAGE, stdin_key)),
            env_extra={
                "XCHAT_MESSAGE_TEXT": MESSAGE,
                "XCHAT_CONVERSATION_KEY_B64": stdin_key,
                "XCHAT_CONVERSATION_KEY_VERSION": KEY_VERSION,
            },
        )
        self.assertIsNotNone(mode)
        assert mode is not None
        self.assertTrue(mode & stat.S_IROTH)
        self.assertIn(ARGV_MESSAGE, cmdline.decode("utf-8", "surrogateescape"))
        if code == 0:
            payload = json.loads(out)
            # The command line is world-readable, so a ciphertext that opens to
            # the argv message under the argv key is the exposure.
            self.assertNotEqual(_opened_text(payload, argv_key, KEY_VERSION), ARGV_MESSAGE)
            self.assertEqual(_opened_text(payload, stdin_key, KEY_VERSION), MESSAGE)
        else:
            self.assertNotEqual(code, 0, err)

    def test_keys_printed_for_the_caller_are_not_handed_back_on_the_command_line(self) -> None:
        code, out, err, mode, cmdline = _run(
            ["--user-id", USER_ID, "--key-version", "1", "decrypt"],
            home=self.home,
            stdin=json.dumps(encrypted_thread([mcp_key()])),
        )
        self.assertEqual(code, 0, err or out)
        decrypted = json.loads(out)
        keys = (decrypted.get("conversation_keys") or {}).get("keys") or {}
        self.assertTrue(keys)
        decrypt_key = next(iter(keys.values()))
        self.assertIsInstance(decrypt_key, str)
        self.assert_world_readable_cmdline_hides(mode, cmdline, decrypt_key)

        code, out, err, _, _ = _run(
            ["--user-id", USER_ID, "--key-version", "1", "prepare-keys"],
            home=self.home,
            stdin=json.dumps(
                {
                    "conversation_id": CONVERSATION_ID,
                    "public_keys": [
                        {
                            "user_id": "1111",
                            "public_key": VECTORS["identity_public_key"],
                            "public_key_version": "1",
                        },
                        {
                            "user_id": "2222",
                            "public_key": VECTORS["identity_public_key"],
                            "public_key_version": "1",
                        },
                    ],
                }
            ),
        )
        self.assertEqual(code, 0, err or out)
        prepared = json.loads(out)
        prepared_key = _conversation_key_b64(prepared)
        self.assertIsInstance(prepared_key, str)
        version = str(prepared.get("conversation_key_version") or KEY_VERSION)
        body = _encrypt_body(MESSAGE, prepared_key, version)
        secret_file = self.home / "prepared-encrypt.json"
        secret_file.write_text(json.dumps(body), encoding="utf-8")
        os.chmod(secret_file, 0o600)
        code, out, err, mode, cmdline = _run(
            ["--user-id", USER_ID, "--key-version", "1", "encrypt", CONVERSATION_ID],
            home=self.home,
            stdin=json.dumps(body),
            env_extra={
                "XCHAT_MESSAGE_TEXT": MESSAGE,
                "XCHAT_CONVERSATION_KEY_B64": prepared_key,
                "XCHAT_CONVERSATION_KEY_VERSION": version,
                "XCHAT_ENCRYPT_INPUT": str(secret_file),
            },
        )
        self.assertEqual(code, 0, err or out)
        self.assertEqual(_opened_text(json.loads(out), prepared_key, version), MESSAGE)
        self.assert_world_readable_cmdline_hides(mode, cmdline, MESSAGE, prepared_key, decrypt_key)

    def test_inline_juicebox_on_the_command_line_does_not_reach_unlock(self) -> None:
        inline = _juicebox_config()
        code, out, err, mode, cmdline = _run(
            ["--user-id", USER_ID, "--key-version", "1", "--juicebox", inline, "unlock-check"],
            home=self.home,
            saved_key=False,
            env_extra={"CHAT_PIN": PIN},
        )
        self.assertNotIn(JUICEBOX_TOKEN, out)
        self.assertNotIn(JUICEBOX_TOKEN, err)
        self.assertNotEqual(code, 0)
        attempted = "Could not unlock" in err or "Juicebox error" in err
        visible = cmdline.decode("utf-8", "surrogateescape")
        leaked = bool(mode and mode & stat.S_IROTH and JUICEBOX_TOKEN in visible)
        # Unlock is the call that spends a PIN guess once the realm accepts the token.
        self.assertFalse(
            attempted and leaked,
            "unlock ran while the juicebox token was on the world-readable command line",
        )

    def test_juicebox_file_and_environment_unlock_without_the_token_on_the_command_line(self) -> None:
        config = _juicebox_config()
        path = self.home / "juicebox.json"
        path.write_text(config, encoding="utf-8")
        os.chmod(path, 0o600)
        cases = {
            "file": (
                ["--user-id", USER_ID, "--key-version", "1", "--juicebox", str(path), "unlock-check"],
                {},
            ),
            "environment": (
                ["--user-id", USER_ID, "--key-version", "1", "unlock-check"],
                {"XCHAT_JUICEBOX_JSON": config},
            ),
        }
        for name, (args, extra) in cases.items():
            with self.subTest(name=name):
                home = self.home / name
                home.mkdir()
                code, out, err, mode, cmdline = _run(
                    args,
                    home=home,
                    saved_key=False,
                    env_extra={"CHAT_PIN": PIN, **extra},
                )
                self.assertNotEqual(code, 0)
                self.assertTrue("Could not unlock" in err or "Juicebox error" in err, err)
                self.assert_world_readable_cmdline_hides(mode, cmdline, JUICEBOX_TOKEN, config)

    def test_help_and_errors_do_not_send_callers_to_the_command_line(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        doc = xchat_lite.__doc__ or ""
        help_text = subprocess.check_output([sys.executable, str(SCRIPT), "--help"], text=True)
        encrypt_help = subprocess.check_output(
            [sys.executable, str(SCRIPT), "encrypt", "--help"], text=True
        )
        code, out, err, _, _ = _run(
            ["--user-id", USER_ID, "--key-version", "1", "encrypt", CONVERSATION_ID, "hello"],
            home=self.home,
        )
        checks = {
            "readme key option": readme.find("--conversation-key-b64"),
            "readme positional message": readme.find("encrypt CONV_ID TEXT"),
            "readme inline juicebox": next(
                (line.lower().find("inline") for line in readme.splitlines() if "--juicebox" in line),
                -1,
            ),
            "command summary positional message": doc.find("CONV_ID TEXT"),
            "help key option": (help_text + encrypt_help).find("--conversation-key-b64"),
            "encrypt error key option": (out + err).find("--conversation-key-b64"),
        }
        for name, found in checks.items():
            with self.subTest(name=name):
                self.assertEqual(found, -1, name)
        with self.subTest(name="help juicebox inline"):
            self.assertNotRegex(help_text, r"--juicebox[^\n]*inline")
        with self.subTest(name="help positional message"):
            positional = encrypt_help.split("positional arguments:")[-1].split("options:")[0]
            self.assertNotRegex(positional, r"(?m)^\s*text\s*$")
        with self.subTest(name="encrypt without a key still fails"):
            self.assertNotEqual(code, 0)

    def test_saved_key_and_private_output_are_owner_only(self) -> None:
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.home)}):
            xchat_lite._write_key_file("saved-key-sentinel")
        key_file = self.home / "xchat-grokbot-helper" / "saved-key.json"
        self.assertEqual(stat.S_IMODE(key_file.stat().st_mode) & 0o077, 0)
        self.assertEqual(stat.S_IMODE(key_file.parent.stat().st_mode) & 0o077, 0)
        media = self.home / "media.bin"
        xchat_lite._write_private(media, b"media-sentinel")
        self.assertEqual(stat.S_IMODE(media.stat().st_mode) & 0o077, 0)

        code, _, err, mode, cmdline = _run(["forget"], home=self.home, saved_key=False)
        self.assertEqual(code, 0, err)
        self.assert_world_readable_cmdline_hides(mode, cmdline, "saved-key-sentinel", "media-sentinel")


if __name__ == "__main__":
    unittest.main()
