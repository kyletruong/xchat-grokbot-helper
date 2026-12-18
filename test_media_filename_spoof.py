"""Sender-controlled attachment filenames must not choose an active file type.

decrypt labels an image, GIF, video, audio, or svg attachment without its
filename, and decrypt-media writes the file the README tells a caller to open.
These tests fail while that file's extension is taken from the sender's
filename. They pass when the file that is written is not an active type, or
when decrypt-media refuses the attachment and leaves no file behind.
"""

import base64
import json
import tempfile
import unittest
from pathlib import Path

import chat_xdk

from test_xchat_lite import (
    PIN,
    SDK_KEY,
    SENDER_ID,
    STRING,
    VECTORS,
    _event,
    _field,
    _list,
    _message_event,
    _string,
    _struct,
    _text,
    _variant,
    media,
    parts_bytes,
    plain_entry_event,
    png,
    received,
    run_cli,
    run_decrypt,
    session_encrypt,
    tool_text,
    vector_chat,
    vector_message,
)

# Extensions an operating system may execute or render as active content when
# the file is opened by its default handler. Types this helper detects for
# ordinary photos, audio, and video are intentionally absent.
_ACTIVE_EXTENSIONS = {
    ".bat",
    ".cmd",
    ".com",
    ".exe",
    ".hta",
    ".htm",
    ".html",
    ".jar",
    ".js",
    ".jse",
    ".lnk",
    ".msi",
    ".ps1",
    ".scr",
    ".svg",
    ".vbe",
    ".vbs",
    ".wsf",
    ".wsh",
}

# Bytes that are not a photo, even when the attachment says they are.
_MARKUP = b"<html><body>not a photo</body></html>"
_SCRIPT = b"@echo off\r\n"


class SenderFilenameExtensionTest(unittest.TestCase):
    """The file decrypt-media returns must not wear a sender-chosen active extension."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.case = 0

    def out_dir(self) -> Path:
        self.case += 1
        path = self.tmp / f"out-{self.case}"
        path.mkdir()
        return path

    def saved(self, name: str, content: bytes) -> str:
        path = self.tmp / name
        path.write_bytes(content)
        return str(path)

    def display_text(self, events: list[str], **extra) -> str:
        """Display text decrypt builds for these events, including the attachment label."""
        payload = {"events": events, **extra}
        return run_decrypt(payload)["messages"][-1]["text"]

    def decrypt_media(self, events: list[str], media_hash_key: str, downloaded: bytes, **extra) -> dict:
        """Run decrypt-media on one saved download and require a non-active file."""
        out_dir = self.out_dir()
        payload = {
            "events": events,
            "media": [
                {
                    "media_hash_key": media_hash_key,
                    "input": self.saved(f"download-{self.case}.bin", downloaded),
                }
            ],
            **extra,
        }
        result = run_cli(
            "--juicebox",
            "{}",
            "decrypt-media",
            "--out-dir",
            str(out_dir),
            pin=PIN,
            stdin=payload,
        )
        shown = self.display_text(events, **extra)
        self.assert_open_path_is_not_active(result, out_dir, shown)
        return result

    def assert_open_path_is_not_active(self, result: dict, out_dir: Path, shown: str) -> None:
        """The path a caller opens, and every file left beside it, is not an active type.

        Refusing the download is safe when nothing was written. Writing the
        decrypted bytes under a neutral or detected-media extension is safe.
        Writing them where the sender's filename says .hta, .bat, .js, .html,
        .jar, .svg, or another active type is not, including when the display
        text still calls the attachment a photo.
        """
        written = [path for path in out_dir.rglob("*") if path.is_file()]
        for path in written:
            self.assertNotIn(
                path.suffix.lower(),
                _ACTIVE_EXTENSIONS,
                f"decrypt shows {shown!r} and wrote {path.name}, which a sender-chosen extension can execute",
            )
        if result["errors"]:
            self.assertEqual(written, [])
            self.assertEqual(result["media"], [])
            return
        [item] = result["media"]
        path = Path(item["path"])
        self.assertIn(path, written)
        self.assertTrue(path.is_relative_to(out_dir))
        self.assertNotIn(path.suffix.lower(), _ACTIVE_EXTENSIONS, f"decrypt shows {shown!r}")

    def test_encrypted_media_keeps_sender_bytes_without_sender_extension(self):
        """A message can call markup or a script a photo and name it .hta, .bat, .js, .html, or .jar."""
        cases = (
            ("holiday.hta", 1, _MARKUP),
            ("holiday.HTA", 1, _SCRIPT),
            ("trip/holiday.bat", 1, _SCRIPT),
            ("photo.png.js", 1, _MARKUP),
            ("notes.html", 1, _MARKUP),
            ("app.jar", 1, b"PK\x03\x04not a photo"),
            ("clip.cmd", 3, _SCRIPT),
            ("card.hta", 2, _MARKUP),
            ("song.html", 4, _MARKUP),
            ("anim.svg", 6, _MARKUP),
            ("page.vbs", 1, b"MsgBox 1\r\n"),
            # Detection would call these bytes a PNG. The filename still wins today.
            ("holiday.hta", 1, png(32, 32)),
        )
        for filename, media_type, payload in cases:
            with self.subTest(filename=filename, media_type=media_type, detected=chat_xdk.detect_mime_type(payload)):
                event, blob = self.encrypted_attachment(filename, media_type, payload)
                result = self.decrypt_media(
                    [event],
                    "AGgkIbPRTG",
                    json.dumps(tool_text(blob)).encode(),
                    conversation_key_events=[VECTORS["key_change_event"]],
                )
                if result["media"]:
                    self.assertEqual(Path(result["media"][0]["path"]).read_bytes(), payload)

    def test_unencrypted_attachment_filename_is_not_the_on_disk_type(self):
        event = plain_entry_event(1, _text(1, "caption"), _list(3, media(1, _text(6, "holiday.hta"))))
        result = self.decrypt_media([event], "hash-key", _MARKUP)
        if result["media"]:
            self.assertEqual(Path(result["media"][0]["path"]).read_bytes(), _MARKUP)

    def test_grok_reply_filename_is_not_the_on_disk_type(self):
        encoded = _string(_struct(_list(1, media(1, _text(6, "holiday.hta")))))
        event = _event(_variant(16, _text(6, "Look"), _field(STRING, 7, encoded)))
        result = self.decrypt_media([event], "hash-key", _MARKUP)
        if result["media"]:
            self.assertEqual(Path(result["media"][0]["path"]).read_bytes(), _MARKUP)

    def test_session_encrypt_filename_override_is_not_the_on_disk_type(self):
        """session-encrypt copies a caller-supplied filename onto an image attachment."""
        image = png(24, 24, 128)
        photo = self.saved("photo.png", image)
        sent = session_encrypt(
            "--out-dir",
            str(self.tmp / "upload"),
            text="caption",
            media=[{"media_hash_key": "AGgkIbPRTG", "input": photo, "filename": "holiday.hta"}],
        )
        event = received(sent)
        result = self.decrypt_media(
            [event],
            "AGgkIbPRTG",
            json.dumps(tool_text(parts_bytes(sent["media"][0]))).encode(),
            conversation_key_events=[VECTORS["key_change_event"]],
            signing_keys=[SDK_KEY],
        )
        if result["media"]:
            self.assertEqual(Path(result["media"][0]["path"]).read_bytes(), image)

    def encrypted_attachment(self, filename: str, media_type: int, payload: bytes) -> tuple[str, bytes]:
        """A message event and the file ciphertext a sender's chatxdk client would upload.

        The attachment fields are the ones session-encrypt passes to encrypt_message.
        The file bytes are bound to that message the way decrypt-media later opens them.
        """
        attachment = {
            "attachment_type": "media",
            "media_hash_key": "AGgkIbPRTG",
            "width": 1,
            "height": 1,
            "filesize_bytes": chat_xdk.encrypted_file_size(len(payload)),
            "filename": filename,
            "media_type": media_type,
        }
        message = vector_message("caption", attachments=[attachment])
        blob = vector_chat().encrypt_file(
            chat_xdk.EncryptFileParams(
                payload,
                message.event_b64,
                "AGgkIbPRTG",
                conversation_key=base64.b64decode(VECTORS["conversation_key"]),
                conversation_key_version="1001",
            )
        )
        event = _message_event(
            base64.b64decode(message.encoded_message_create_event),
            SENDER_ID,
            "1111:2222",
        )
        return event, blob
