"""The program: listens until stdin closes, talking JSON lines with Earwig.

Events go to stdout, one JSON object a line; commands come on stdin,
likewise.  Anything else the program or its libraries print goes to
stderr, so stdout carries the protocol only.  See README.md.
"""

import argparse
import json
import math
import os
import queue
import signal
import sys
import threading

from . import __version__, models
from .detector import SetupError
from .listener import Listener, seconds_to_bytes


def _protocol_stream():
    """Return stdout for the protocol, and send what else is printed there to stderr."""
    stream = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return stream


def _read_commands(events: queue.Queue) -> None:
    for line in sys.stdin:
        if line.strip():
            events.put(("command", line))
    events.put(("quit", None))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="earwig-pincer",
        description="Record the microphone, listen for a wake word, and hand the audio over to Earwig.")
    parser.add_argument("--model", action="append", dest="models", metavar="NAME_OR_PATH",
                        help="wake-word model: a known one's name, as zelda for its newest version, "
                             "a version's, as zelda_v4, or an .onnx file; "
                             f"repeatable (default: {models.DEFAULT_WAKE_WORD})")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="score from 0 to 1 that counts as the wake word (default: 0.5)")
    parser.add_argument("--refractory", type=float, default=1.0, metavar="SECONDS",
                        help="seconds after a wake word in which none is reported (default: 1.0)")
    parser.add_argument("--debug", nargs="?", type=float, const=math.inf, metavar="SCORE",
                        help="also report the peak score of each wake word, and with SCORE, "
                             "of each rise to SCORE or above that wasn't one, as peak events")
    parser.add_argument("--scores", action="store_true",
                        help="report every 80 ms block's wake-word scores as scores events, "
                             "never resetting the detector; implies --debug")
    parser.add_argument("--no-vad", dest="vad", action="store_false",
                        help="don't follow speech with Silero VAD: no speech events")
    parser.add_argument("--vad-threshold", type=float, default=0.5, metavar="SCORE",
                        help="VAD score from 0 to 1 at which speech starts (default: 0.5)")
    parser.add_argument("--vad-end-threshold", type=float, metavar="SCORE",
                        help="VAD score below which speech can end "
                             "(default: 0.15 below --vad-threshold)")
    parser.add_argument("--vad-onset", type=float, default=0.12, metavar="SECONDS",
                        help="how long speech lasts before it counts (default: 0.12)")
    parser.add_argument("--vad-hangover", type=float, default=0.3, metavar="SECONDS",
                        help="how long without speech before it ends (default: 0.3)")
    parser.add_argument("--wake-vad", type=float, metavar="SCORE",
                        help="report a wake word only if the VAD scored SCORE or more "
                             "in the second before it (default: report all)")
    parser.add_argument("--buffer", type=float, default=3.0, metavar="SECONDS",
                        help="seconds of audio kept, how far back a recording can start (default: 3.0)")
    parser.add_argument("--device", default="default",
                        help="input device, as named in the system's sound settings (default: default)")
    parser.add_argument("--input", metavar="WAV",
                        help="read a 16 kHz, 16-bit mono WAV file instead of the microphone")
    parser.add_argument("--realtime", action="store_true",
                        help="with --input, read it at the pace it would be recorded")
    parser.add_argument("--list-devices", action="store_true", help="list the input devices and exit")
    parser.add_argument("--list-devices-verbose", action="store_true", help="list detailed input devices information and exit")
    parser.add_argument("--list-mme-microphones", action="store_true", help="list the MME microphones available and exit")

    parser.add_argument("--models-dir", metavar="DIR",
                        help="where model files are kept, and downloaded to "
                             "(default: $XDG_DATA_HOME/earwig-pincer/models, "
                             "$XDG_DATA_HOME being ~/.local/share if unset)")
    parser.add_argument("--no-download", dest="download", action="store_false",
                        help="don't download missing models; fail instead")
    parser.add_argument("--download-models", nargs="*", metavar="NAME",
                        help=f"download the models NAMES (default: {models.DEFAULT_WAKE_WORD}), the feature models "
                             "and Silero VAD, unless already there, and exit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)
    if args.scores and args.debug is None:
        args.debug = math.inf
    if not 0 < args.vad_threshold <= 1:
        parser.error("--vad-threshold must be above 0, and at most 1")
    if args.vad_end_threshold is not None and not 0 < args.vad_end_threshold <= args.vad_threshold:
        parser.error("--vad-end-threshold must be above 0, and at most --vad-threshold")
    if args.vad_onset < 0 or args.vad_hangover < 0:
        parser.error("--vad-onset and --vad-hangover can't be negative")
    if args.wake_vad is not None and not args.vad:
        parser.error("--wake-vad needs the VAD, which --no-vad turns off")
    return args


def _say_downloading(model) -> None:
    license = model.license or "license unstated"
    print(f"earwig-pincer: downloading {model.file} ({license}) from {model.url}", file=sys.stderr)


def _download(args) -> int:
    """Download the models --download-models names, and those all need; print their files."""

    store = models.Models(args.models_dir, notify=_say_downloading)
    wanted = [models.MELSPECTROGRAM, models.EMBEDDING] + ([models.SILERO_VAD] if args.vad else [])
    try:
        for name in args.download_models or [models.DEFAULT_WAKE_WORD]:
            model = models.wake_word_named(name)
            if model is None:
                raise SetupError(f"no model named {name!r} "
                                 f"(they are: {models.wake_word_names()})")
            wanted.append(model)
        for model in wanted:
            print(store.path(model))
    except SetupError as err:
        print(f"earwig-pincer: {err}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if args.list_devices:
        from .sources import input_devices

        for name in input_devices():
            print(name)
        return 0

    if args.list_devices_verbose:
        from .sources import input_devices_verbose

        for entry in input_devices_verbose():
            for k,v in entry.items():
                print(f"{k}:\t{v}")
            print()

        return 0

    if args.list_mme_microphones:
        from .sources import get_mme_microphones

        for index, mic in get_mme_microphones():
            if mic['max_input_channels'] > 0:
                print(f"Index {index}: {mic['name']}")

        return 0


    if args.download_models is not None:
        return _download(args)

    protocol = _protocol_stream()

    def emit(event: dict) -> None:
        protocol.write(json.dumps(event) + "\n")

    def downloading(model) -> None:
        emit({"event": "downloading", "model": model.file, "url": model.url,
              "license": model.license})
        _say_downloading(model)

    events: queue.Queue = queue.Queue()
    source = None
    listener = None
    try:
        from .detector import OpenWakeWord

        store = models.Models(args.models_dir, download=args.download, notify=downloading)
        detector = OpenWakeWord([store.wake_word(spec) for spec in args.models or [models.DEFAULT_WAKE_WORD]],
                                store.path(models.MELSPECTROGRAM), store.path(models.EMBEDDING))
        speech = None
        if args.vad:
            from .speech import Speech
            from .vad import SileroVAD

            speech = Speech(SileroVAD(store.path(models.SILERO_VAD)), emit, threshold=args.vad_threshold,
                            end_threshold=args.vad_end_threshold, onset_seconds=args.vad_onset,
                            hangover_seconds=args.vad_hangover,
                            keep_bytes=seconds_to_bytes(args.buffer), debug=args.debug is not None)
        if args.input:
            from .sources import WavFile

            source = WavFile(args.input, events, realtime=args.realtime)
        else:
            from .sources import Microphone

            source = Microphone(args.device, events)
        listener = Listener(detector, emit, buffer_seconds=args.buffer,
                            threshold=args.threshold, refractory_seconds=args.refractory,
                            debug_floor=args.debug, speech=speech, wake_vad=args.wake_vad,
                            scores=args.scores)
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_: events.put(("quit", None)))
        threading.Thread(target=_read_commands, args=(events,), daemon=True).start()
        emit({"event": "ready", "device": source.name, "models": detector.names,
              "rate": 16000, "buffer": listener.ring_max,
              "vad": speech.settings() if speech else None})
        source.start()
        while True:
            try:
                kind, value = events.get(timeout=0.5)
            except queue.Empty:
                continue
            if kind == "audio":
                listener.audio(value)
            elif kind == "command":
                if not listener.command(value):
                    break
            elif kind == "end":
                listener.close()  # Its last peaks and speech before the end
                emit({"event": "end", "position": listener.position})
                break
            elif kind == "quit":
                break
        return 0
    except SetupError as err:
        emit({"event": "error", "message": str(err)})
        print(f"earwig-pincer: {err}", file=sys.stderr)
        return 1
    except Exception as err:  # e.g. PortAudio refusing the device
        emit({"event": "error", "message": f"{type(err).__name__}: {err}"})
        raise
    finally:
        if listener:
            listener.close()
        if source:
            source.close()
