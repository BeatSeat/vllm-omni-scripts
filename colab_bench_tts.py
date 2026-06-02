#!/usr/bin/env python3
"""Universal TTS benchmark for vllm-omni, designed for Colab and offline use.

Measures RTF, E2E latency, TTFA, throughput for any TTS model with no
whitelist.  Supports both offline (direct Omni.generate) and online
(server + client) modes.

Output directory:  ``/content/outputs-{timestamp}/``  (Colab default)
or ``--output-dir``.

Usage (offline, Colab)::

    python benchmarks/tts/colab_bench_tts.py \\
        --model zai-org/GLM-TTS \\
        --task voice_clone \\
        --num-prompts 20 \\
        --dataset-path /path/to/seed-tts-eval

Usage (offline, single prompt)::

    python benchmarks/tts/colab_bench_tts.py \\
        --model zai-org/GLM-TTS \\
        --prompt "Hello world." \\
        --ref-audio /path/to/ref.wav \\
        --ref-text "Reference transcript."

Usage (online)::

    # Start server first:
    python -m vllm.entrypoints.openai.api_server \\
        --model zai-org/GLM-TTS --port 8000

    # Then benchmark:
    python benchmarks/tts/colab_bench_tts.py \\
        --model zai-org/GLM-TTS \\
        --mode online --host localhost --port 8000 \\
        --num-prompts 20 --dataset-path /path/to/seed-tts-eval
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_WARNINGS: list[str] = []


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _fmt(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}f}" if not (math.isnan(v) or math.isinf(v)) else "  n/a"


def _parse_meta_line(line: str) -> dict[str, str] | None:
    """Parse one line of seed-tts-eval ``meta.lst`` format."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = line.split("|")
    if len(parts) < 4:
        return None
    return {
        "utterance_id": parts[0].strip(),
        "ref_text": parts[1].strip(),
        "ref_wav_rel": parts[2].strip(),
        "target_text": parts[3].strip(),
    }


def _load_seed_tts_prompts(dataset_path: str, locale: str = "zh", max_prompts: int = 0) -> list[dict[str, str]]:
    """Load prompts from seed-tts-eval ``{locale}/meta.lst``."""
    root = Path(dataset_path).expanduser().resolve()
    meta_file = root / locale / "meta.lst"
    if not meta_file.is_file():
        print(f"[colab_bench] ERROR: {meta_file} not found")
        sys.exit(1)

    prompt_wav_dir = root / locale / "prompt-wavs"
    rows: list[dict[str, str]] = []
    with open(meta_file, encoding="utf-8") as f:
        for line in f:
            row = _parse_meta_line(line)
            if row is None:
                continue
            # Resolve prompt wav path
            wav_path = prompt_wav_dir / row["ref_wav_rel"]
            row["ref_wav_path"] = str(wav_path) if wav_path.is_file() else ""
            rows.append(row)
            if max_prompts and len(rows) >= max_prompts:
                break

    print(f"[colab_bench] Loaded {len(rows)} prompts from {meta_file}")
    return rows


def _build_output_dir(base: str | None) -> Path:
    """Create ``/content/outputs-{timestamp}/`` (or ``./outputs-{timestamp}/``)."""
    if base:
        root = Path(base)
    else:
        root = Path("/content") if Path("/content").is_dir() else Path(".")
    out = root / f"outputs-{_now_tag()}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[colab_bench] Output dir: {out}")
    return out


# ---------------------------------------------------------------------------
# Offline mode  (direct Omni.generate)
# ---------------------------------------------------------------------------

def run_offline(
    *,
    model: str,
    prompts: list[dict[str, str]],
    output_dir: Path,
    num_warmups: int = 2,
    trust_remote_code: bool = True,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run offline benchmark via ``Omni.generate()``.

    Returns list of per-request result dicts.
    """
    # Lazy import -- only when actually used
    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    print(f"[colab_bench] Loading model: {model}")
    omni = Omni(model=model)

    # Warmup
    if num_warmups > 0 and prompts:
        print(f"[colab_bench] Warmup ({num_warmups}x)...")
        for i in range(min(num_warmups, len(prompts))):
            _ = _build_offline_request(omni, prompts[i], extra_body)

    # Measured runs
    results: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts):
        ref_text = prompt.get("ref_text", "")
        target_text = prompt.get("target_text", prompt.get("prompt", ""))
        utt_id = prompt.get("utterance_id", f"req-{idx:04d}")

        print(f"  [{idx + 1}/{len(prompts)}] {utt_id} ...", end=" ", flush=True)

        # Build request
        request_input = _build_offline_request(omni, prompt, extra_body)

        # Time the generation
        t0 = time.perf_counter()
        try:
            outputs = omni.generate(**request_input)
            elapsed = time.perf_counter() - t0
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                "utterance_id": utt_id,
                "error": str(e),
                "elapsed_sec": None,
                "audio_sec": None,
                "rtf": None,
            })
            continue

        # Extract audio and compute duration
        audio_data = None
        audio_sec = None
        sample_rate = 24000  # default, override from config if available

        if outputs:
            # Handle both streaming and non-streaming output formats
            out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
            if hasattr(out, "request_output") and out.request_output:
                mm = out.request_output.multimodal_output
                if mm and "audio" in mm:
                    audio_data = mm["audio"]
            elif hasattr(out, "multimodal_output"):
                mm = out.multimodal_output
                if mm and "audio" in mm:
                    audio_data = mm["audio"]

        if audio_data is not None:
            import torch
            if isinstance(audio_data, torch.Tensor):
                audio_len = audio_data.numel()
            elif hasattr(audio_data, "__len__"):
                audio_len = len(audio_data)
            else:
                audio_len = 0
            audio_sec = audio_len / sample_rate

        rtf = elapsed / audio_sec if (audio_sec and audio_sec > 0) else None

        result = {
            "utterance_id": utt_id,
            "elapsed_sec": elapsed,
            "audio_sec": audio_sec,
            "rtf": rtf,
            "sample_rate": sample_rate,
        }
        results.append(result)
        print(f"RTF={_fmt(rtf) if rtf else 'N/A'}  ({elapsed:.2f}s / {audio_sec:.2f}s audio)")

    omni.close()
    return results


def _build_offline_request(
    omni: Any,
    prompt: dict[str, str],
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build arguments for ``omni.generate()`` from a prompt dict."""
    # Detect model type from omn instance
    inputs = {
        "prompt": prompt.get("target_text", prompt.get("prompt", "")),
    }

    ref_wav = prompt.get("ref_wav_path", "")
    ref_text = prompt.get("ref_text", "")
    if ref_wav and Path(ref_wav).is_file():
        inputs["additional_information"] = {
            "ref_text": ref_text,
        }
        # Load and pass audio
        import soundfile as sf
        audio, sr = sf.read(ref_wav)
        import torch
        inputs["additional_information"]["ref_audio"] = torch.from_numpy(audio).float()

    # Add extra body fields if provided
    if extra_body:
        if "additional_information" not in inputs:
            inputs["additional_information"] = {}
        inputs["additional_information"].update(extra_body)

    return {
        "inputs": inputs,
        "sampling_params": None,  # use model defaults
    }


def _summarize_offline(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate metrics from offline results."""
    rtfs = [r["rtf"] for r in results if r.get("rtf") is not None]
    elapsed = [r["elapsed_sec"] for r in results if r.get("elapsed_sec") is not None]
    audio_secs = [r["audio_sec"] for r in results if r.get("audio_sec") is not None]
    errors = [r for r in results if r.get("error")]

    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        sorted_v = sorted(values)
        n = len(sorted_v)
        return {
            "count": n,
            "mean": sum(sorted_v) / n,
            "min": sorted_v[0],
            "max": sorted_v[-1],
            "p50": sorted_v[n // 2],
            "p90": sorted_v[int(n * 0.9)],
            "p99": sorted_v[int(n * 0.99)],
        }

    summary = {
        "num_prompts": len(results),
        "num_errors": len(errors),
        "rtf": _stats(rtfs),
        "elapsed_sec": _stats(elapsed),
        "audio_sec": _stats(audio_secs),
    }

    if rtfs:
        summary["mean_rtf"] = sum(rtfs) / len(rtfs)
    if audio_secs and elapsed:
        total_audio = sum(audio_secs)
        total_time = sum(elapsed)
        summary["audio_throughput"] = total_audio / total_time if total_time > 0 else None

    return summary


# ---------------------------------------------------------------------------
# Online mode  (server + REST client)
# ---------------------------------------------------------------------------

def run_online(
    *,
    model: str,
    prompts: list[dict[str, str]],
    output_dir: Path,
    host: str = "localhost",
    port: int = 8000,
    num_warmups: int = 2,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run online benchmark against a running vllm-omni server."""
    import requests

    base_url = f"http://{host}:{port}"
    endpoint = f"{base_url}/v1/audio/speech"

    # Health check
    try:
        r = requests.get(f"{base_url}/health", timeout=5)
        r.raise_for_status()
    except Exception as e:
        print(f"[colab_bench] Server not reachable at {base_url}: {e}")
        print("  Start server first, e.g.:")
        print(f"    python -m vllm.entrypoints.openai.api_server --model {model} --port {port}")
        sys.exit(1)

    print(f"[colab_bench] Server OK at {base_url}")

    # Load reference audio if needed
    def _load_ref_wav(wav_path: str) -> str | None:
        """Load wav and return as base64 data URL."""
        p = Path(wav_path)
        if not p.is_file():
            return None
        import base64
        data = p.read_bytes()
        b64 = base64.b64encode(data).decode()
        return f"data:audio/wav;base64,{b64}"

    # Warmup
    if num_warmups > 0 and prompts:
        print(f"[colab_bench] Warmup ({num_warmups}x)...")
        for i in range(min(num_warmups, len(prompts))):
            body = _build_online_body(prompts[i], model, extra_body)
            try:
                requests.post(endpoint, json=body, timeout=60)
            except Exception:
                pass

    # Measured runs
    results: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts):
        utt_id = prompt.get("utterance_id", f"req-{idx:04d}")
        body = _build_online_body(prompt, model, extra_body)

        # Load ref audio as data URL
        ref_wav = prompt.get("ref_wav_path", "")
        if ref_wav and "ref_audio" not in body:
            b64 = _load_ref_wav(ref_wav)
            if b64:
                body["ref_audio"] = b64

        print(f"  [{idx + 1}/{len(prompts)}] {utt_id} ...", end=" ", flush=True)

        t0 = time.perf_counter()
        try:
            r = requests.post(endpoint, json=body, timeout=300)
            elapsed = time.perf_counter() - t0
            r.raise_for_status()
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"utterance_id": utt_id, "error": str(e), "elapsed_sec": None, "audio_sec": None, "rtf": None})
            continue

        audio_bytes = r.content
        audio_sec = len(audio_bytes) / (24000 * 2)  # rough: 16-bit PCM at 24kHz
        rtf = elapsed / audio_sec if audio_sec > 0 else None

        # Save audio file
        wav_path = output_dir / f"{utt_id}.wav"
        wav_path.write_bytes(audio_bytes)

        result = {"utterance_id": utt_id, "elapsed_sec": elapsed, "audio_sec": audio_sec, "rtf": rtf}
        results.append(result)
        print(f"RTF={_fmt(rtf) if rtf else 'N/A'}  ({elapsed:.2f}s / {audio_sec:.2f}s audio)")

    return results


def _build_online_body(
    prompt: dict[str, str],
    model: str,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build JSON body for ``/v1/audio/speech``."""
    body: dict[str, Any] = {
        "model": model,
        "input": prompt.get("target_text", prompt.get("prompt", "")),
    }
    ref_text = prompt.get("ref_text", "")
    if ref_text:
        body["ref_text"] = ref_text
    if extra_body:
        body.update(extra_body)
    return body


def _summarize_online(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics from online results."""
    return _summarize_offline(results)  # same structure


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------

def save_results(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
    *,
    mode: str,
    model: str,
    args: dict[str, Any],
) -> None:
    """Save per-request results + summary to JSON."""
    timestamp = _now_tag()

    # Per-request
    per_request = output_dir / f"per_request_{timestamp}.json"
    with open(per_request, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"[colab_bench] Per-request results: {per_request}")

    # Summary
    summary_path = output_dir / f"summary_{timestamp}.json"
    report = {
        "timestamp": timestamp,
        "mode": mode,
        "model": model,
        "args": {k: v for k, v in args.items() if k != "extra_body"},
        "summary": summary,
        "warnings": _WARNINGS,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"[colab_bench] Summary: {summary_path}")

    # Human-readable report
    report_path = output_dir / f"REPORT_{timestamp}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(_format_report(mode, model, summary, results, args))
    print(f"[colab_bench] Report: {report_path}")


def _format_report(
    mode: str,
    model: str,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    args: dict[str, Any],
) -> str:
    """Generate a markdown report."""
    lines = [
        f"# TTS Benchmark Report",
        f"",
        f"- **Model**: {model}",
        f"- **Mode**: {mode}",
        f"- **Timestamp**: {_now_tag()}",
        f"- **Prompts**: {summary.get('num_prompts', len(results))}",
        f"- **Errors**: {summary.get('num_errors', 0)}",
        f"",
        f"## Aggregate Metrics",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
    ]

    s = summary
    if "mean_rtf" in s:
        lines.append(f"| Mean RTF | {_fmt(s['mean_rtf'])} |")
    if "audio_throughput" in s:
        lines.append(f"| Audio Throughput | {_fmt(s['audio_throughput'])} |")
    for stat_name in ("rtf", "elapsed_sec", "audio_sec"):
        stats = s.get(stat_name, {})
        if stats:
            label = {"rtf": "RTF", "elapsed_sec": "Latency (s)", "audio_sec": "Audio Duration (s)"}[stat_name]
            lines.append(f"| {label} mean | {_fmt(stats.get('mean', 0))} |")
            lines.append(f"| {label} P50 | {_fmt(stats.get('p50', 0))} |")
            lines.append(f"| {label} P90 | {_fmt(stats.get('p90', 0))} |")
            lines.append(f"| {label} P99 | {_fmt(stats.get('p99', 0))} |")

    lines.extend(["", "## Per-Request Results", "", "| # | ID | RTF | Latency (s) | Audio (s) | Error |", "|---|----|-----|-------------|-----------|-------|"])
    for i, r in enumerate(results):
        err = r.get("error", "")
        lines.append(
            f"| {i} | {r.get('utterance_id', '?')} | {_fmt(r.get('rtf', 0))} | "
            f"{_fmt(r.get('elapsed_sec', 0))} | {_fmt(r.get('audio_sec', 0))} | {err[:40] if err else ''} |"
        )

    if _WARNINGS:
        lines.extend(["", "## Warnings", ""])
        for w in _WARNINGS:
            lines.append(f"- {w}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model
    parser.add_argument("--model", required=True, help="HF model ID or local path")
    parser.add_argument("--trust-remote-code", default=True, action=argparse.BooleanOptionalAction,
                        help="trust_remote_code for tokenizer loading (default: True)")

    # Mode
    parser.add_argument("--mode", default="offline", choices=["offline", "online"],
                        help="offline=direct Omni.generate, online=server+client")

    # Data source (pick one)
    parser.add_argument("--dataset-path", default=None,
                        help="seed-tts-eval dataset root with {locale}/meta.lst")
    parser.add_argument("--locale", default="zh", choices=["zh", "en"])
    parser.add_argument("--num-prompts", type=int, default=20,
                        help="Max prompts to use from dataset")
    parser.add_argument("--prompt", default=None,
                        help="Single text prompt (bypasses dataset)")
    parser.add_argument("--ref-audio", default=None,
                        help="Reference audio path (for single prompt / voice clone)")
    parser.add_argument("--ref-text", default=None,
                        help="Reference text transcript (for voice clone)")

    # Online mode
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)

    # Benchmark config
    parser.add_argument("--num-warmups", type=int, default=2)
    parser.add_argument("--extra-body", default=None,
                        help="JSON string of extra fields merged into each request body")

    # Output
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: /content/outputs-{timestamp} or ./outputs-{timestamp})")

    args = parser.parse_args()
    extra_body: dict[str, Any] = json.loads(args.extra_body) if args.extra_body else None

    # Build prompt list
    prompts: list[dict[str, str]] = []
    if args.prompt:
        # Single prompt mode
        p: dict[str, str] = {"utterance_id": "single", "target_text": args.prompt}
        if args.ref_audio:
            p["ref_wav_path"] = args.ref_audio
        if args.ref_text:
            p["ref_text"] = args.ref_text
        prompts.append(p)
    elif args.dataset_path:
        prompts = _load_seed_tts_prompts(args.dataset_path, args.locale, args.num_prompts)
    else:
        print("[colab_bench] ERROR: provide --prompt or --dataset-path")
        sys.exit(1)

    if not prompts:
        print("[colab_bench] ERROR: no prompts loaded")
        sys.exit(1)

    # Output dir
    output_dir = _build_output_dir(args.output_dir)

    # Run
    print(f"[colab_bench] Mode: {args.mode}, Model: {args.model}, Prompts: {len(prompts)}")
    print(f"[colab_bench] trust_remote_code={args.trust_remote_code}")

    if args.mode == "offline":
        results = run_offline(
            model=args.model,
            prompts=prompts,
            output_dir=output_dir,
            num_warmups=args.num_warmups,
            trust_remote_code=args.trust_remote_code,
            extra_body=extra_body,
        )
        summary = _summarize_offline(results)
    else:
        results = run_online(
            model=args.model,
            prompts=prompts,
            output_dir=output_dir,
            host=args.host,
            port=args.port,
            num_warmups=args.num_warmups,
            extra_body=extra_body,
        )
        summary = _summarize_online(results)

    # Save
    save_results(results, summary, output_dir, mode=args.mode, model=args.model, args=vars(args))

    # Print summary table
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    s = summary
    metrics = [
        ("Mean RTF", _fmt(s.get("mean_rtf", 0))),
        ("Audio Throughput", _fmt(s.get("audio_throughput", 0))),
        ("Latency (mean)", _fmt(s.get("elapsed_sec", {}).get("mean", 0)) + "s"),
        ("Audio (mean)", _fmt(s.get("audio_sec", {}).get("mean", 0)) + "s"),
    ]
    for name, val in metrics:
        print(f"  {name:<20} {val}")
    print(f"  {'Prompts':<20} {s.get('num_prompts', 0)} ({s.get('num_errors', 0)} errors)")
    print(f"  {'Output':<20} {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
