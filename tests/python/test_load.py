"""asrfront.load: WAV / raw PCM decoding (M9.2).

The first part only needs Python's ``wave`` module and the reference pipeline in
``reference.py``. The second part (``load`` dependency group, imageio-ffmpeg) writes files with
ffmpeg in every supported codec and compares with whisper's exact ffmpeg command line.
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

import asrfront

import reference as ref
from audio_signals import DATA_DIR
from helpers import ffmpeg_is_reference_build

CORPUS = sorted((Path(__file__).parent.parent / "fuzz" / "corpus").iterdir())

# ffmpeg's float path is CPU dependent (docs/load.md, "Other platforms"): bit-exact comparisons
# only against ffmpeg on x86-64 with AVX2 + FMA3, otherwise up to 1 LSB.
FFMPEG_EXACT = ffmpeg_is_reference_build()


def write_wav(path: Path, x: np.ndarray, sr: int = 16000) -> Path:
    """16-bit PCM WAV via the stdlib (x: int16, (n,) or (n, ch))."""
    x = np.asarray(x, np.int16)
    ch = 1 if x.ndim == 1 else x.shape[1]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    return path


def noise_s16(n: int, ch: int = 1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.clip(rng.standard_normal((n, ch)) * 8000, -32768, 32767).astype(np.int16)
    x[:4] = [[32767] * ch, [-32768] * ch, [0] * ch, [1] * ch]
    return x[:, 0] if ch == 1 else x


# ---------------------------------------------------------------------------------------------
# API behavior (no ffmpeg needed)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("ch", [1, 2, 6])
def test_wav_s16_matches_reference(tmp_path, ch):
    x = noise_s16(20000, ch, seed=ch)
    path = write_wav(tmp_path / "a.wav", x)
    y = asrfront.load(path)
    assert y.dtype == np.float32 and y.ndim == 1 and y.flags.c_contiguous
    np.testing.assert_array_equal(y, ref.ffmpeg_load_float(x, "s16", 16000))


def test_jfk(tmp_path):
    with wave.open(str(DATA_DIR / "jfk.wav")) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    y = asrfront.load(DATA_DIR / "jfk.wav")
    np.testing.assert_array_equal(y, x.astype(np.float32) / 32768)
    np.testing.assert_array_equal(asrfront.load(str(DATA_DIR / "jfk.wav")), y)


def test_bytes_equal_path(tmp_path):
    path = write_wav(tmp_path / "a.wav", noise_s16(5000, 2))
    data = path.read_bytes()
    expected = asrfront.load(path)
    for src in (data, bytearray(data), memoryview(data), np.frombuffer(data, np.uint8)):
        np.testing.assert_array_equal(asrfront.load(src), expected)


@pytest.mark.parametrize("kind", ["u8", "s16", "s16_44k_stereo", "s32", "f32", "f64", "raw"])
def test_unaligned_input(tmp_path, kind):
    """Samples are read in place when aligned and converted otherwise: same output."""
    rng = np.random.default_rng(1)
    if kind in ("f32", "f64"):
        x = (rng.standard_normal(4001) * 0.3).astype(np.float32 if kind == "f32" else np.float64)
        data = _float_wav(tmp_path / "a.wav", x).read_bytes()
    elif kind == "raw":
        data = noise_s16(4001).tobytes()
    else:
        width = {"u8": 1, "s32": 4}.get(kind, 2)
        ch, sr = (2, 44100) if kind == "s16_44k_stereo" else (1, 16000)
        body = rng.integers(0, 256, 4001 * ch * width, dtype=np.uint8).tobytes()
        with wave.open(str(tmp_path / "a.wav"), "wb") as w:
            w.setnchannels(ch)
            w.setsampwidth(width)
            w.setframerate(sr)
            w.writeframes(body)
        data = (tmp_path / "a.wav").read_bytes()
    expected = asrfront.load(bytes(data))
    for offset in range(8):
        buf = np.zeros(len(data) + 8, np.uint8)
        buf[offset : offset + len(data)] = np.frombuffer(data, np.uint8)
        np.testing.assert_array_equal(asrfront.load(buf[offset : offset + len(data)]), expected)


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.name)
def test_info_matches_load(path):
    data = path.read_bytes()
    raw = path.suffix in (".pcm", ".raw")
    for src in [path] if raw else [path, data]:
        try:
            y = asrfront.load(src)
        except ValueError as e:
            # ADPCM block headers are checked by load only: where they are corrupt, info may
            # pass or reject the sample rate instead
            try:
                asrfront.info(src)
            except ValueError as e2:
                if "malformed" not in str(e) or "malformed" in str(e2):
                    assert str(e2) == str(e)
                else:
                    assert "unsupported audio format" in str(e2)
            continue
        info = asrfront.info(src)
        assert isinstance(info, asrfront.AudioInfo)
        assert info.n_samples == len(y) and info.duration == len(y) / 16000
        assert info.channels >= 1 and info.sample_rate >= 1000 and info.n_frames >= 0
        if len(y) > 1:
            with pytest.raises(ValueError, match="longer than max_duration"):
                asrfront.info(src, max_duration=(len(y) - 1) / 16000)
            assert asrfront.info(src, max_duration=len(y) / 16000) == info


def test_info_fields(tmp_path):
    path = write_wav(tmp_path / "a.wav", noise_s16(44100, 2), sr=44100)
    info = asrfront.info(path)
    assert info == ("WAV", 44100, 2, 44100, len(asrfront.load(path)))
    assert asrfront.info(noise_s16(1600).tobytes()) == ("raw PCM", 16000, 1, 1600, 1600)
    with pytest.raises(ValueError, match="MP4"):
        asrfront.info(b"\0\0\0\x20ftypM4A " + bytes(64))


def test_raw_pcm(tmp_path):
    x = noise_s16(3001)
    expected = x.astype(np.float32) / 32768
    for ext in (".pcm", ".raw", ".PCM"):
        p = tmp_path / f"a{ext}"
        p.write_bytes(x.tobytes())
        np.testing.assert_array_equal(asrfront.load(p), expected)
    # bytes without a container header are raw PCM
    np.testing.assert_array_equal(asrfront.load(x.tobytes()), expected)
    # odd trailing byte is dropped
    np.testing.assert_array_equal(asrfront.load(x.tobytes() + b"\x01"), expected)
    # a .pcm path is raw even if it starts like a WAV file
    wav = write_wav(tmp_path / "w.wav", x).read_bytes()
    (tmp_path / "w.pcm").write_bytes(wav)
    assert len(asrfront.load(tmp_path / "w.pcm")) == len(wav) // 2


@pytest.mark.parametrize("pattern", [b"\xff\xff", b"\xff\xfb", b"\xff\xfb\x90\x64", b"\x00\x00"])
def test_raw_bytes_not_mistaken_for_mp3(pattern):
    data = pattern * (8192 // len(pattern))
    assert len(asrfront.load(data)) == len(data) // 2


@pytest.mark.parametrize(
    "prefix",
    [bytes(64), b"\x01\x02junk\xff\xfb", bytes(1000) + b"\xff" * 3],
    ids=["zeros", "junk", "long"],
)
@pytest.mark.parametrize("corpus", ["cbr.mp3", "vbr_stereo.mp3", "no_xing.mp3"])
def test_mp3_after_leading_junk(tmp_path, prefix, corpus):
    """Bytes before the first frame (ffmpeg resyncs past them) are skipped, also after an ID3
    tag, instead of failing (path) or decoding the file as raw PCM (bytes)."""
    mp3 = (Path(__file__).parent.parent / "fuzz" / "corpus" / corpus).read_bytes()
    if mp3[:3] == b"ID3":  # the junk goes before the first frame: drop the file's own tag
        mp3 = mp3[10 + sum(b << (21 - 7 * i) for i, b in enumerate(mp3[6:10])) :]
    expected = asrfront.load(mp3)
    assert len(expected) > 0
    np.testing.assert_array_equal(asrfront.load(prefix + mp3), expected)
    path = tmp_path / "a.mp3"
    path.write_bytes(prefix + mp3)
    np.testing.assert_array_equal(asrfront.load(path), expected)
    id3 = b"ID3\x03\x00\x00\x00\x00\x00\x0a" + bytes(10)  # an empty 10-byte tag body
    np.testing.assert_array_equal(asrfront.load(id3 + prefix + mp3), expected)


def test_mp3_scan_is_bounded(tmp_path):
    # frames are searched for in the first 64 KiB only
    mp3 = (Path(__file__).parent.parent / "fuzz" / "corpus" / "cbr.mp3").read_bytes()
    path = tmp_path / "a.mp3"
    path.write_bytes(bytes(70000) + mp3)
    with pytest.raises(ValueError, match="no known container header"):
        asrfront.load(path)


@pytest.mark.parametrize(
    "data, name",
    [
        (b"\0\0\0\x20ftypM4A " + bytes(4000), "MP4 / M4A"),
        (b"OggS" + bytes(4000), "Ogg"),
        (b"\x1a\x45\xdf\xa3" + bytes(4000), "Matroska / WebM"),
        (b"RIFF\0\x10\0\0AVI " + bytes(4000), "AVI"),
        (b"#!AMR\n" + bytes(4000), "AMR"),
        ((b"\xff\xf1\x50\x80\x01\x00\xfc" + bytes(1)) * 500, "AAC"),
    ],
)
def test_unsupported_bytes_not_raw_pcm(data, name):
    """Bytes of a known unsupported container raise instead of decoding as raw PCM noise."""
    with pytest.raises(ValueError, match=f"unsupported audio format \\({re.escape(name)}"):
        asrfront.load(data)


def test_raw_bytes_not_mistaken_for_aac():
    # an ADTS-like sync word whose frame length does not lead to a second one: raw PCM
    data = b"\xff\xf1\x50\x80\x01\x00\xfc" + bytes(8193)
    assert len(asrfront.load(data)) == len(data) // 2


def test_empty():
    assert asrfront.load(b"").shape == (0,)
    assert asrfront.load(b"").dtype == np.float32


@pytest.mark.parametrize("path", CORPUS, ids=lambda p: p.name)
def test_max_duration_boundary(path):
    """Every container and codec: n output samples pass max_duration = n / 16000, and one
    sample less is rejected."""
    try:
        n = len(asrfront.load(path))
    except ValueError:
        pytest.skip("regression seed the loader rejects")
    if n == 0:
        pytest.skip("regression seed without audio: no max_duration to test")
    np.testing.assert_array_equal(asrfront.load(path, max_duration=n / 16000), asrfront.load(path))
    if n > 1:
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.load(path, max_duration=(n - 1) / 16000)
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.load(path.read_bytes(), max_duration=(n - 1) / 16000)


def test_max_duration_values(tmp_path):
    path = write_wav(tmp_path / "a.wav", noise_s16(16000))
    assert len(asrfront.load(path, max_duration=1)) == 16000
    assert len(asrfront.load(path, max_duration=np.float32(1.5))) == 16000
    for d in (1.1 - 0.1, 0.29 * 100 / 29):  # 1.0 up to float rounding: still 16000 samples
        assert len(asrfront.load(path, max_duration=d)) == 16000
    for bad in (0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_duration must be"):
            asrfront.load(path, max_duration=bad)
    for bad in ("1", True):
        with pytest.raises(TypeError, match="max_duration must be a number"):
            asrfront.load(path, max_duration=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="longer than max_duration=1e-09 s"):
        asrfront.load(path, max_duration=1e-9)  # rounded up to one sample
    assert len(asrfront.load(b"", max_duration=1)) == 0


@pytest.mark.parametrize("duration", [1e20, 1e308, np.finfo(np.float64).max])
def test_max_duration_large_finite_values(tmp_path, duration):
    path = write_wav(tmp_path / "a.wav", noise_s16(100))
    expected = asrfront.load(path)
    np.testing.assert_array_equal(asrfront.load(path, max_duration=duration), expected)
    np.testing.assert_array_equal(asrfront.load(path.read_bytes(), max_duration=duration), expected)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a sparse file")
def test_max_duration_file_larger_than_memory(tmp_path):
    """A 1 TiB streamed WAV (sparse; more than RAM + swap) is rejected from its prefix: no
    buffer of the file's size is allocated first (that raised MemoryError)."""
    path = write_wav(tmp_path / "huge.wav", noise_s16(100))
    data = bytearray(path.read_bytes())
    data[40:44] = b"\xff\xff\xff\xff"  # data chunk size: streamed, read to the end
    path.write_bytes(bytes(data))
    try:
        os.truncate(path, 1 << 40)
    except OSError:
        pytest.skip("no sparse files here")
    with pytest.raises(ValueError, match="longer than max_duration"):
        asrfront.load(path, max_duration=60)
    with pytest.raises(ValueError, match="longer than max_duration"):
        asrfront.info(path, max_duration=60)


def test_max_duration_reads_long_files_partly(tmp_path):
    """With max_duration, a WAV / raw PCM file far longer than it is rejected from its first
    MiB, not read whole; files the prefix cannot decide, and allowed ones, are read whole."""
    from asrfront import _load

    x = noise_s16(16000 * 120)  # 2 min, 3.7 MiB
    wav = write_wav(tmp_path / "long.wav", x)
    pcm = tmp_path / "long.pcm"
    pcm.write_bytes(x.tobytes())
    aiff = tmp_path / "long.aiff"  # a later SSND / COMM chunk could change the count
    aiff.write_bytes(b"FORM\0\0\0\0AIFF" + b"\0" * (len(x) * 2))
    for path, raw, rejected_early in [
        (wav, _load._RAW_NEVER, True),
        (pcm, _load._RAW_FORCE, True),
        (aiff, _load._RAW_NEVER, False),
    ]:
        size = path.stat().st_size
        with open(path, "rb") as f:
            data = _load._read_file(f, raw, 16000 * 10)
        assert len(data) == (1 << 20 if rejected_early else size)
        for limit in [0, 16000 * 1000]:  # read whole
            with open(path, "rb") as f:
                assert _load._read_file(f, raw, limit).tobytes() == path.read_bytes()
    for path in [wav, pcm]:
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.load(path, max_duration=10)
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.info(path, max_duration=10)
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.load(path, max_duration=119.99)  # only the whole file tells
        np.testing.assert_array_equal(
            asrfront.load(path, max_duration=120), x.astype(np.float32) / 32768
        )


def test_error_details(tmp_path):
    """Errors say what is unsupported (or which container is broken) and list what is."""
    wav = write_wav(tmp_path / "a.wav", noise_s16(100)).read_bytes()
    mp3_in_wav = wav[:20] + struct.pack("<H", 0x55) + wav[22:]
    with pytest.raises(
        ValueError,
        match=r"unsupported audio format \(WAV: format tag 0x0055 "
        r"\(MP3\)\); supported: WAV",
    ):
        asrfront.load(mp3_in_wav)
    with pytest.raises(ValueError, match=r"'.*x\.wav': unsupported audio format \(no known "):
        (tmp_path / "x.wav").write_bytes(b"not audio at all")
        asrfront.load(tmp_path / "x.wav")
    with pytest.raises(ValueError, match=r"malformed or truncated audio file \(WAV\)"):
        asrfront.load(wav[:30])


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        asrfront.load(tmp_path / "missing.wav")
    garbage = tmp_path / "x.wav"
    garbage.write_bytes(b"not audio at all")
    with pytest.raises(ValueError, match="x.wav.*unsupported"):
        asrfront.load(garbage)
    (tmp_path / "empty.wav").write_bytes(b"")
    with pytest.raises(ValueError):
        asrfront.load(tmp_path / "empty.wav")
    truncated = write_wav(tmp_path / "t.wav", noise_s16(100)).read_bytes()[:30]
    with pytest.raises(ValueError, match="malformed"):
        asrfront.load(truncated)
    with pytest.raises(ValueError, match="unsupported"):  # outside 1 kHz .. 384 kHz
        asrfront.load(write_wav(tmp_path / "r.wav", noise_s16(100), sr=500))
    with pytest.raises(TypeError):
        asrfront.load(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        asrfront.load(np.zeros(10, np.int16))
    with pytest.raises(ValueError, match="contiguous"):
        asrfront.load(memoryview(b"abcdef")[::2])
    with pytest.raises(FileNotFoundError):  # a str is always a path, never data
        asrfront.load("RIFF....WAVE")


def test_concurrent_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    paths = [write_wav(tmp_path / f"{i}.wav", noise_s16(16000, 2, seed=i)) for i in range(8)]
    expected = [asrfront.load(p) for p in paths]
    with ThreadPoolExecutor(8) as ex:
        for got, want in zip(ex.map(asrfront.load, paths * 4), expected * 4):
            np.testing.assert_array_equal(got, want)


def test_concurrent_threads_resampled(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    # more rates than the resampler cache holds, so entries are evicted and recreated while
    # other threads use them; the interpolated 44056 Hz bank is never cached
    rates = [8000, 11025, 22050, 32000, 44100, 48000, 44056]
    paths = [
        write_wav(tmp_path / f"{sr}.wav", noise_s16(sr // 2, 2, seed=sr), sr=sr) for sr in rates
    ]
    expected = [asrfront.load(p) for p in paths]
    with ThreadPoolExecutor(8) as ex:
        for got, want in zip(ex.map(asrfront.load, paths * 6), expected * 6):
            np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------------------------
# Against ffmpeg (whisper's load_audio command line)
# ---------------------------------------------------------------------------------------------


def _ffmpeg():
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    return imageio_ffmpeg.get_ffmpeg_exe()


def assert_ffmpeg_equal(ours: np.ndarray, theirs: np.ndarray) -> None:
    """Same length; bit-exact against the reference ffmpeg build, else within 1 LSB."""
    if FFMPEG_EXACT:
        np.testing.assert_array_equal(ours, theirs)
        return
    assert len(ours) == len(theirs), (len(ours), len(theirs))
    diff = np.abs(ours.astype(np.float64) - theirs) * 32768
    assert diff.max(initial=0) <= 1, f"max diff {diff.max()} LSB"


def whisper_load_audio(path: Path) -> np.ndarray:
    cmd = [
        _ffmpeg(),
        "-nostdin",
        "-threads",
        "0",
        "-i",
        str(path),
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768


def ffmpeg_write(
    path: Path,
    x: np.ndarray,
    codec: str,
    layout: str | None = None,
    extra: tuple[str, ...] = (),
    sr: int = 16000,
) -> Path:
    """Encode float64 samples (n, ch) at rate sr to a file with ffmpeg."""
    ch = x.shape[1]
    lay = ["-ch_layout", layout] if layout else ["-ac", str(ch)]
    cmd = [
        _ffmpeg(),
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "f64le",
        "-ar",
        str(sr),
        *lay,
        "-i",
        "-",
        "-acodec",
        codec,
        *extra,
        str(path),
    ]
    subprocess.run(cmd, input=np.ascontiguousarray(x).tobytes(), check=True)
    return path


def signal(n: int, ch: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None] / 16000
    x = 0.3 * rng.standard_normal((n, ch)) + 0.4 * np.sin(2 * np.pi * 300 * t * (1 + np.arange(ch)))
    x[rng.integers(0, n, 30)] = 1.2  # clipping peaks
    return x


CODECS = [
    "pcm_u8",
    "pcm_s16le",
    "pcm_s24le",
    "pcm_s32le",
    "pcm_f32le",
    "pcm_f64le",
    "pcm_alaw",
    "pcm_mulaw",
]


@pytest.mark.parametrize("ch", [1, 2, 3, 4, 6, 8])
@pytest.mark.parametrize("codec", CODECS)
def test_ffmpeg_codecs(tmp_path, codec, ch):
    if codec in ("pcm_alaw", "pcm_mulaw") and ch > 2:
        ch = 2
    path = ffmpeg_write(tmp_path / "a.wav", signal(12000, ch, ch), codec)
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


@pytest.mark.parametrize(
    "layout",
    [
        "mono",
        "stereo",
        "2.1",
        "3.0",
        "3.0(back)",
        "quad",
        "quad(side)",
        "4.0",
        "5.0",
        "5.0(side)",
        "5.1",
        "5.1(side)",
        "6.1",
        "7.1",
        "7.1(wide)",
        "FL+FR+FLC+FRC",
        "FL+FR+TFL+TFR",
        "FL+FR+FC+LFE+BL+BR+FLC+FRC",
    ],
)
@pytest.mark.parametrize("codec", ["pcm_s16le", "pcm_f32le", "pcm_s24le"])
def test_ffmpeg_layouts(tmp_path, layout, codec):
    """WAVE_FORMAT_EXTENSIBLE channel masks written by ffmpeg."""
    n_ch = {
        "mono": 1,
        "stereo": 2,
        "2.1": 3,
        "3.0": 3,
        "3.0(back)": 3,
        "quad": 4,
        "quad(side)": 4,
        "4.0": 4,
        "5.0": 5,
        "5.0(side)": 5,
        "5.1": 6,
        "5.1(side)": 6,
        "6.1": 7,
        "7.1": 8,
        "7.1(wide)": 8,
    }.get(layout, layout.count("+") + 1)
    path = ffmpeg_write(tmp_path / "a.wav", signal(8000, n_ch, n_ch), codec, layout=layout)
    try:
        expected = whisper_load_audio(path)
    except subprocess.CalledProcessError:
        pytest.skip(f"ffmpeg cannot downmix {layout}")
    assert_ffmpeg_equal(asrfront.load(path), expected)


def test_ffmpeg_rf64(tmp_path):
    path = ffmpeg_write(
        tmp_path / "a.wav", signal(9000, 2, 1), "pcm_s16le", extra=("-rf64", "always")
    )
    assert path.read_bytes()[:4] == b"RF64"
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


def _patch_data_size(data: bytes, value: int) -> bytes:
    i = data.index(b"data")
    return data[: i + 4] + struct.pack("<I", value) + data[i + 8 :]


@pytest.mark.parametrize("case", ["size0", "sizeFFFF", "truncated", "partial_frame", "trailing"])
def test_ffmpeg_damaged_files(tmp_path, case):
    good = ffmpeg_write(tmp_path / "g.wav", signal(4000, 2, 3), "pcm_s16le").read_bytes()
    if case == "size0":
        data = _patch_data_size(good, 0)
    elif case == "sizeFFFF":
        data = _patch_data_size(good, 0xFFFFFFFF)
    elif case == "truncated":
        data = good[: len(good) - 1000]
    elif case == "partial_frame":
        data = good[: len(good) - 3]
    else:  # a trailing chunk after the data
        data = good + b"LIST\x04\x00\x00\x00abcd"
    path = tmp_path / "d.wav"
    path.write_bytes(data)
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


def _float_wav(path: Path, x: np.ndarray) -> Path:
    body = np.ascontiguousarray(x).tobytes()
    bits = x.dtype.itemsize * 8
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 3, 1, 16000, 16000 * bits // 8, bits // 8, bits))
        f.write(b"data" + struct.pack("<I", len(body)) + body)
    return path


SPECIALS = [np.nan, np.inf, -np.inf, 1e30, -1e30, 1e5, -1e5, 65535.0, -65535.0, 1.5, -1.9, 0.5]


def test_ffmpeg_float_specials_f64(tmp_path):
    """f64 out-of-range / non-finite samples: ffmpeg's scalar rule, reproduced exactly."""
    x = np.repeat(np.array(SPECIALS, np.float64), 37)
    path = _float_wav(tmp_path / "s.wav", x)
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


def test_ffmpeg_float_specials_f32(tmp_path):
    """f32: exact while |x| < 65536; beyond that ffmpeg is position-dependent (docs/load.md)."""
    if not FFMPEG_EXACT:
        pytest.skip("ffmpeg's handling of NaN / inf / huge floats is CPU specific")
    x = np.repeat(np.array(SPECIALS, np.float32), 37)
    path = _float_wav(tmp_path / "s.wav", x)
    ours, theirs = asrfront.load(path), whisper_load_audio(path)
    with np.errstate(invalid="ignore", over="ignore"):
        wild = ~(np.abs(x.astype(np.float64)) < 65536)
    assert_ffmpeg_equal(ours[~wild], theirs[~wild])
    assert np.all(ours[wild] == -1.0)
    scalar_rule = ref.ffmpeg_load_float(x.astype(np.float64), "f64", 16000)
    assert np.all((theirs[wild] == -1.0) | (theirs[wild] == scalar_rule[wild]))


@pytest.mark.parametrize(
    "ch,mask",
    [
        (2, 0b111),
        (2, 0b1),
        (3, 0b11),
        (2, 0),
        (3, 0),
        (6, 0x3F),
        (6, 0x60F),
        (4, 0x33),
        (2, 1 << 19),
    ],
)
def test_ffmpeg_mismatched_channel_mask(tmp_path, ch, mask):
    """Masks naming too few / too many / unknown positions fall back to the default layout."""
    x = (np.random.default_rng(ch).standard_normal((5000, ch)) * 5000).astype(np.int16)
    body = x.tobytes()
    guid = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, ch, 16000, 32000 * ch, 2 * ch, 16, 22, 16, mask) + guid
    data = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    data += b"data" + struct.pack("<I", len(body)) + body
    path = tmp_path / "m.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


# ---------------------------------------------------------------------------------------------
# Resampling (M9.3), against ffmpeg
# ---------------------------------------------------------------------------------------------

# Rates whose output length matches ffmpeg exactly (docs/load.md, "Output length").
EXACT_LENGTH_RATES = {8000, 11025, 12000, 24000, 32000, 48000, 96000}


def assert_matches_ffmpeg(ours: np.ndarray, theirs: np.ndarray, sr: int, tol_lsb: int = 0) -> None:
    """Same samples (to tol_lsb); length exact or (for some rates) the last sample may differ."""
    if sr in EXACT_LENGTH_RATES:
        assert len(ours) == len(theirs)
    else:
        assert abs(len(ours) - len(theirs)) <= 1, (len(ours), len(theirs))
    n = min(len(ours), len(theirs))
    if not FFMPEG_EXACT:
        tol_lsb = max(tol_lsb, 1)  # ffmpeg's own float kernel differs on other CPUs
    diff = np.abs(ours[:n].astype(np.float64) - theirs[:n]) * 32768
    assert diff.max(initial=0) <= tol_lsb, f"max diff {diff.max()} LSB, {np.sum(diff > 0)} differ"


RATES = [8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000]


@pytest.mark.parametrize("sr", RATES)
@pytest.mark.parametrize("ch", [1, 2, 6])
@pytest.mark.parametrize("codec", ["pcm_u8", "pcm_s16le", "pcm_s24le", "pcm_f32le", "pcm_f64le"])
def test_ffmpeg_resampled(tmp_path, codec, ch, sr):
    path = ffmpeg_write(tmp_path / "a.wav", signal(sr // 2 + 13, ch, sr), codec, sr=sr)
    # f64 with >= 5 channels: <= 1 LSB in rare near-tie samples (docs/load.md, Downmix)
    tol = 1 if codec == "pcm_f64le" and ch >= 5 else 0
    assert_matches_ffmpeg(asrfront.load(path), whisper_load_audio(path), sr, tol_lsb=tol)


@pytest.mark.parametrize("sr", [16494, 44056])
@pytest.mark.parametrize("codec", ["pcm_u8", "pcm_s16le", "pcm_f64le"])
def test_ffmpeg_resampled_interpolated_mode(tmp_path, codec, sr):
    """Non-standard rates: <= 1 LSB (docs/load.md)."""
    path = ffmpeg_write(tmp_path / "a.wav", signal(sr // 2, 1, sr), codec, sr=sr)
    assert_matches_ffmpeg(asrfront.load(path), whisper_load_audio(path), sr, tol_lsb=1)


@pytest.mark.parametrize(
    "sr,ch,codec",
    [
        (44100, 2, "pcm_s16le"),
        (48000, 1, "pcm_s24le"),
        (22050, 2, "pcm_f32le"),
        (8000, 1, "pcm_mulaw"),
    ],
)
def test_ffmpeg_speech_resampled(tmp_path, sr, ch, codec):
    """11 s of real speech converted to another rate / layout / codec."""
    path = tmp_path / "speech.wav"
    subprocess.run(
        [
            _ffmpeg(),
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(DATA_DIR / "jfk.wav"),
            "-ar",
            str(sr),
            "-ac",
            str(ch),
            "-acodec",
            codec,
            str(path),
        ],
        check=True,
    )
    assert_matches_ffmpeg(asrfront.load(path), whisper_load_audio(path), sr)


# ---------------------------------------------------------------------------------------------
# FLAC and MP3 (M9.4), against ffmpeg
# ---------------------------------------------------------------------------------------------

FLAC_FMTS = {
    "s16": ("-sample_fmt", "s16"),
    "s24": ("-sample_fmt", "s32", "-bits_per_raw_sample", "24"),
}


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("ch", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("fmt", ["s16", "s24"])
def test_ffmpeg_flac(tmp_path, fmt, ch, sr):
    """FLAC is lossless: bit-exact (sample-wise and, for most rates, in length)."""
    x = signal(sr // 3 + 5, ch, ch * 10 + sr)
    path = ffmpeg_write(tmp_path / "a.flac", x, "flac", extra=FLAC_FMTS[fmt], sr=sr)
    assert_matches_ffmpeg(asrfront.load(path), whisper_load_audio(path), sr)


@pytest.mark.parametrize("layout", ["2.1", "3.0", "quad(side)", "5.0(side)", "5.1(side)"])
def test_ffmpeg_flac_layouts(tmp_path, layout):
    n_ch = {"2.1": 3, "3.0": 3, "quad(side)": 4, "5.0(side)": 5, "5.1(side)": 6}[layout]
    path = ffmpeg_write(tmp_path / "a.flac", signal(8000, n_ch, n_ch), "flac", layout=layout)
    assert_ffmpeg_equal(asrfront.load(path), whisper_load_audio(path))


MP3_MODES = {
    "cbr": ("-b:a", "128k"),
    "vbr": ("-q:a", "2"),
    "cbr_no_xing": ("-b:a", "64k", "-write_xing", "0"),
    "id3v1": ("-b:a", "96k", "-write_id3v1", "1"),
    "no_id3": ("-b:a", "96k", "-id3v2_version", "0"),
}


def assert_mp3_close(ours: np.ndarray, theirs: np.ndarray) -> None:
    """Different decoders (dr_mp3 vs. ffmpeg's mp3float): same length and alignment, <= 1 LSB."""
    assert len(ours) == len(theirs)
    diff = np.abs(ours.astype(np.float64) - theirs) * 32768
    assert diff.max(initial=0) <= 1, f"max diff {diff.max()} LSB"
    assert np.mean(diff > 0) < 0.05


@pytest.mark.parametrize("sr", [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000])
@pytest.mark.parametrize("ch", [1, 2])
@pytest.mark.parametrize("mode", list(MP3_MODES))
def test_ffmpeg_mp3(tmp_path, mode, ch, sr):
    x = signal(sr * 3 // 4, ch, ch + sr)
    path = ffmpeg_write(tmp_path / "a.mp3", x, "libmp3lame", extra=MP3_MODES[mode], sr=sr)
    assert_mp3_close(asrfront.load(path), whisper_load_audio(path))


@pytest.mark.parametrize("codec,ext", [("libmp3lame", "mp3"), ("flac", "flac")])
def test_ffmpeg_speech_compressed(tmp_path, codec, ext):
    """11 s of real speech at 44.1 kHz stereo."""
    path = tmp_path / f"speech.{ext}"
    subprocess.run(
        [
            _ffmpeg(),
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(DATA_DIR / "jfk.wav"),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-acodec",
            codec,
            str(path),
        ],
        check=True,
    )
    ours, theirs = asrfront.load(path), whisper_load_audio(path)
    if ext == "flac":
        assert_matches_ffmpeg(ours, theirs, 44100)
    else:
        assert abs(len(ours) - len(theirs)) <= 1
        n = min(len(ours), len(theirs))
        assert np.abs(ours[:n] - theirs[:n]).max() * 32768 <= 1


@pytest.mark.parametrize("ext", ["flac", "mp3"])
def test_compressed_bytes_and_misnamed(tmp_path, ext):
    """Detection is by content: bytes input and a wrong file extension both work."""
    codec = {"flac": "flac", "mp3": "libmp3lame"}[ext]
    path = ffmpeg_write(tmp_path / f"a.{ext}", signal(16000, 2, 0), codec, sr=44100)
    expected = asrfront.load(path)
    np.testing.assert_array_equal(asrfront.load(path.read_bytes()), expected)
    other = tmp_path / "audio.wav"
    other.write_bytes(path.read_bytes())
    np.testing.assert_array_equal(asrfront.load(other), expected)


@pytest.mark.parametrize("ext", ["flac", "mp3"])
def test_max_duration_compressed(tmp_path, ext):
    """Compressed formats stop decoding at the limit (past the first 65536-frame buffer)."""
    codec = {"flac": "flac", "mp3": "libmp3lame"}[ext]
    path = ffmpeg_write(tmp_path / f"a.{ext}", np.zeros((10 * 48000, 2)), codec, sr=48000)
    n = len(asrfront.load(path))
    assert len(asrfront.load(path, max_duration=n / 16000)) == n
    for d in (1.0, 5.0, (n - 1) / 16000):
        with pytest.raises(ValueError, match="longer than max_duration"):
            asrfront.load(path, max_duration=d)


@pytest.mark.parametrize("frac", [0.3, 0.5, 0.8])
def test_damaged_flac_frames_skipped(tmp_path, frac):
    """A damaged FLAC frame is dropped and decoding goes on (like ffmpeg): no error, and the
    audio after it is kept rather than truncated."""
    path = ffmpeg_write(tmp_path / "a.flac", signal(16000 * 20, 2, 3), "flac", sr=44100)
    data = bytearray(path.read_bytes())
    full = len(asrfront.load(bytes(data)))
    i = int(len(data) * frac)
    data[i : i + 64] = bytes(b ^ 0xA5 for b in data[i : i + 64])
    y = asrfront.load(bytes(data))
    assert full - 3 * 1672 <= len(y) < full and np.all(np.isfinite(y))  # 4608-frame blocks


@pytest.mark.parametrize("ext", ["flac", "mp3"])
def test_truncated_compressed(tmp_path, ext):
    """Truncated files decode a prefix (or fail cleanly) instead of crashing."""
    codec = {"flac": "flac", "mp3": "libmp3lame"}[ext]
    data = ffmpeg_write(tmp_path / f"a.{ext}", signal(32000, 2, 1), codec, sr=32000).read_bytes()
    full = len(asrfront.load(data))
    for cut in [10, 100, 1000, len(data) // 3, len(data) // 2, len(data) - 7]:
        try:
            y = asrfront.load(data[:cut])
        except ValueError:
            continue
        assert len(y) <= full and np.all(np.isfinite(y))
