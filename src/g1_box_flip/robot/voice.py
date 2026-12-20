"""Spoken announcements on the G1's own speaker (docs/point_tag.md, "Voice"): recorded clips in assets/voice, no network.

The player is a process of its own: sending a clip takes time in Python, and the arms' 250 Hz command thread must not wait
for it. Nothing here raises into the routine or makes it wait: without sound the robot does the same motions.

Try the speaker alone (no motion):  python src/g1_box_flip/robot/voice.py --iface end0 match tokyo osaka fukuoka mismatch
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import wave

CLIPS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "assets", "voice")
RATE = 16000        # the G1 plays 16 kHz mono 16 bit only
CHUNK = 96000       # bytes per message (3 s), as Unitree's example
CHUNK_WAIT_S = 1.0  # between two messages of one clip, as Unitree's example
GAP_S = 0.15        # after a clip: a new stream cuts the one that still plays


def load_clip(name: str) -> bytes:
    with wave.open(os.path.join(CLIPS, f"{name}.wav"), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{name}.wav: needs {RATE} Hz, mono, 16 bit")
        return w.readframes(w.getnframes())


class Voice:
    """say(name) returns at once; clips play one after the other in the order they were asked for."""

    def __init__(self, iface: str, command: list[str] | None = None):
        self._proc = None
        try:
            self._proc = subprocess.Popen(command or [sys.executable, os.path.abspath(__file__), "--iface", iface],
                                          stdin=subprocess.PIPE, text=True, start_new_session=True)  # Ctrl-C is for the arms
        except OSError as e:
            print(f"voice: off ({e})", flush=True)

    def say(self, name: str) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.write(name + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as e:
            print(f"voice: off, the player has stopped ({e})", flush=True)
            self._proc = None

    def close(self) -> None:
        """No more clips; those already asked for are still played."""
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except OSError:  # the player has gone already: nothing left to close
            pass
        self._proc = None


def connect(iface: str):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

    ChannelFactoryInitialize(0, iface)
    client = AudioClient()
    client.SetTimeout(5.0)
    client.Init()
    return client


def play(client, name: str) -> None:
    pcm = load_clip(name)
    stream, t0 = str(int(time.time() * 1000)), time.time()
    for i in range(0, len(pcm), CHUNK):
        if i:
            time.sleep(CHUNK_WAIT_S)
        code = client.PlayStream("g1_box_flip", stream, pcm[i:i + CHUNK])
        code = code[0] if isinstance(code, tuple) else code
        if code != 0:
            print(f"voice: {name} refused by the robot, code {code}", flush=True)
            return
    time.sleep(max(0.0, len(pcm) / (2 * RATE) + GAP_S - (time.time() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", required=True)
    ap.add_argument("clips", nargs="*", help="play these and stop; none: names from stdin, one per line")
    args = ap.parse_args()
    try:
        client = connect(args.iface)
        if args.clips:
            print("speaker volume (code, value):", client.GetVolume(), flush=True)
    except Exception as e:  # noqa: BLE001  SDK without audio, wrong interface: the robot works on without sound
        raise SystemExit(f"voice: off ({type(e).__name__}: {e})")
    for name in args.clips or iter(sys.stdin.readline, ""):
        try:
            play(client, name.strip())
        except Exception as e:  # noqa: BLE001  one clip missing or refused: the next may play
            print(f"voice: {name.strip()} not played ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
