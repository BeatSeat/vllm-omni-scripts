#!/usr/bin/env python3
"""TTS accuracy evaluation CLI for vllm-omni.

Reads ``per_request_*.json`` + generated WAV files from a ``colab_bench_tts.py``
output directory, runs ASR-based metrics on each sample, and writes structured
results.

Metrics:
  - WER  (Word Error Rate, via faster-whisper + jiwer)
  - CER  (Character Error Rate, for Chinese)
  - Speaker SIM  (cosine similarity via speechbrain ECAPA)
  - UTMOS (naturalness MOS via utmos2)

Usage::

    # Basic (evaluate first 50 samples)
    python benchmarks/tts/colab_eval_tts.py \\
        --results-dir /content/outputs-20260531T120000Z \\
        --dataset /content/seed-tts-eval

    # Full evaluation on all samples
    python benchmarks/tts/colab_eval_tts.py \\
        --results-dir /content/outputs-20260531T120000Z \\
        --dataset /content/seed-tts-eval \\
        --num-samples -1

    # English
    python benchmarks/tts/colab_eval_tts.py \\
        --results-dir /content/outputs-20260531T120000Z \\
        --dataset /content/seed-tts-eval \\
        --language en
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _fmt(v: float, digits: int = 4) -> str:
    return f"{v:.{digits}f}" if not (math.isnan(v) or math.isinf(v)) else "  n/a"


def _find_per_request(results_dir: Path) -> Path | None:
    for f in results_dir.iterdir():
        if f.name.startswith("per_request_") and f.suffix == ".json":
            return f
    return None


def _find_ref_wav(dataset_root: Path, utterance_id: str, locale: str) -> Path | None:
    """Search for reference WAV in seed-tts-eval structure."""
    for p in [
        dataset_root / locale / "prompt-wavs" / f"{utterance_id}.wav",
        dataset_root / "prompt-wavs" / f"{utterance_id}.wav",
        dataset_root / f"{utterance_id}.wav",
    ]:
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Lazy-loaded model wrappers (import on first use to avoid heavy startup)
# ---------------------------------------------------------------------------

class _ASR:
    """faster-whisper wrapper, loaded lazily."""
    _model = None

    @classmethod
    def transcribe(cls, wav_path: str, language: str = "zh") -> str:
        if cls._model is None:
            from faster_whisper import WhisperModel
            cls._model = WhisperModel("base", device="cuda", compute_type="float16")
        segments, _ = cls._model.transcribe(wav_path, language=language)
        return " ".join(s.text for s in segments)


class _SpeakerModel:
    """speechbrain ECAPA wrapper, loaded lazily."""
    _model = None

    @classmethod
    def similarity(cls, wav_gen: str, wav_ref: str) -> float:
        if cls._model is None:
            from speechbrain.inference.speaker import EncoderClassifier
            cls._model = EncoderClassifier.from_hparams(
                "speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": "cuda"},
            )
        import torch
        import soundfile as sf
        gen = torch.tensor(sf.read(wav_gen)[0]).unsqueeze(0)
        ref = torch.tensor(sf.read(wav_ref)[0]).unsqueeze(0)
        emb_gen = cls._model.encode_batch(gen).squeeze()
        emb_ref = cls._model.encode_batch(ref).squeeze()
        return torch.nn.functional.cosine_similarity(emb_gen, emb_ref, dim=0).item()


class _UTMOS:
    """utmos2 wrapper, loaded lazily."""
    _predictor = None

    @classmethod
    def score(cls, wav_path: str) -> float:
        if cls._predictor is None:
            from utmos2 import MOSModel
            cls._predictor = MOSModel()
        return cls._predictor(wav_path)


# ---------------------------------------------------------------------------
# Core eval logic
# ---------------------------------------------------------------------------

def evaluate_one(
    wav_gen: str,
    wav_ref: str | None,
    expected_text: str,
    language: str = "zh",
    skip_sim: bool = False,
    skip_utmos: bool = False,
) -> dict[str, Any]:
    """Run all accuracy metrics on a single generated WAV.

    Args:
        wav_gen: Path to generated audio.
        wav_ref: Path to reference prompt audio (for SIM). None = skip SIM.
        expected_text: Ground-truth transcript.
        language: Language code for ASR.
        skip_sim: Skip speaker similarity (no ref audio available).
        skip_utmos: Skip UTMOS (faster).

    Returns:
        Dict with keys: wer, cer, sim, utmos.
    """
    import jiwer

    # ASR → WER/CER
    transcribed = _ASR.transcribe(wav_gen, language=language)
    wer = jiwer.wer(expected_text, transcribed)
    cer = jiwer.cer(expected_text, transcribed)

    result: dict[str, Any] = {
        "wer": round(wer, 6),
        "cer": round(cer, 6),
        "transcribed": transcribed,
    }

    # Speaker SIM
    if wav_ref and not skip_sim:
        try:
            sim = _SpeakerModel.similarity(wav_gen, wav_ref)
            result["sim"] = round(sim, 6)
        except Exception as e:
            result["sim"] = None
            result["sim_error"] = str(e)
    else:
        result["sim"] = None

    # UTMOS
    if not skip_utmos:
        try:
            result["utmos"] = round(_UTMOS.score(wav_gen), 6)
        except Exception as e:
            result["utmos"] = None
            result["utmos_error"] = str(e)
    else:
        result["utmos"] = None

    return result


def run_eval(
    results_dir: Path,
    dataset_root: Path | None,
    *,
    num_samples: int = 50,
    language: str = "zh",
    skip_sim: bool = False,
    skip_utmos: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate all samples in a benchmark output directory.

    Args:
        results_dir: Output dir from colab_bench_tts.py.
        dataset_root: Root of seed-tts-eval dataset (for reference WAVs).
        num_samples: Number of samples to evaluate (-1 = all).
        language: Language code for ASR.
        skip_sim: Skip speaker similarity.
        skip_utmos: Skip UTMOS.

    Returns:
        (per_sample_results, summary_dict)
    """
    # Find per_request JSON
    per_request_path = _find_per_request(results_dir)
    if per_request_path is None:
        print(f"[colab_eval] ERROR: no per_request_*.json found in {results_dir}")
        sys.exit(1)

    with open(per_request_path, encoding="utf-8") as f:
        requests = json.load(f)

    if num_samples > 0:
        requests = requests[:num_samples]

    print(f"[colab_eval] Loaded {len(requests)} requests from {per_request_path.name}")
    print(f"[colab_eval] Language: {language}")

    results: list[dict[str, Any]] = []
    for idx, req in enumerate(requests):
        uid = req.get("utterance_id", f"req-{idx:04d}")
        expected = req.get("target_text", req.get("prompt", ""))

        # Find generated WAV
        wav_gen = results_dir / f"{uid}.wav"
        if not wav_gen.is_file():
            # Try without extension
            candidates = list(results_dir.glob(f"{uid}.*"))
            wav_gen = candidates[0] if candidates else None

        if wav_gen is None or not wav_gen.is_file():
            print(f"  [{idx + 1}/{len(requests)}] {uid}: SKIP (no WAV)")
            results.append({"utterance_id": uid, "error": "no_wav", "wer": None, "cer": None, "sim": None, "utmos": None})
            continue

        # Find reference WAV for SIM
        wav_ref = None
        if dataset_root and not skip_sim:
            wav_ref = _find_ref_wav(dataset_root, uid, language)
            # Also try the path from the request JSON
            if wav_ref is None:
                rel = req.get("ref_wav_rel", "")
                if rel:
                    wav_ref = dataset_root / language / "prompt-wavs" / rel
                    if not wav_ref.is_file():
                        wav_ref = None

        print(f"  [{idx + 1}/{len(requests)}] {uid} ...", end=" ", flush=True)

        try:
            m = evaluate_one(str(wav_gen), str(wav_ref) if wav_ref else None, expected, language, skip_sim=skip_sim, skip_utmos=skip_utmos)
            m["utterance_id"] = uid
            results.append(m)
            parts = []
            if m.get("wer") is not None:
                parts.append(f"WER={_fmt(m['wer'])}")
            if m.get("sim") is not None:
                parts.append(f"SIM={_fmt(m['sim'])}")
            if m.get("utmos") is not None:
                parts.append(f"UTMOS={_fmt(m['utmos'])}")
            print("  ".join(parts) if parts else "done")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"utterance_id": uid, "error": str(e), "wer": None, "cer": None, "sim": None, "utmos": None})

    # Summary
    summary = _summarize(results)
    return results, summary


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics across all samples."""
    metrics = {"wer": [], "cer": [], "sim": [], "utmos": []}
    errors = 0
    for r in results:
        if r.get("error"):
            errors += 1
            continue
        for k in metrics:
            v = r.get(k)
            if v is not None:
                metrics[k].append(v)

    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        sv = sorted(values)
        n = len(sv)
        return {
            "count": n,
            "mean": sum(sv) / n,
            "min": sv[0],
            "max": sv[-1],
            "p50": sv[n // 2],
            "p90": sv[int(n * 0.9)],
            "p99": sv[int(n * 0.99)],
        }

    summary: dict[str, Any] = {
        "num_samples": len(results),
        "num_errors": errors,
    }
    for k in metrics:
        if metrics[k]:
            summary[k] = _stats(metrics[k])
            summary[f"mean_{k}"] = summary[k]["mean"]

    return summary


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
    *,
    dataset_name: str,
    language: str,
    args: dict[str, Any],
) -> None:
    """Save eval results to JSON + markdown report."""
    ts = _now_tag()

    # Per-sample
    per_sample = output_dir / f"eval_{ts}.json"
    with open(per_sample, "w", encoding="utf-8") as f:
        # Strip transcribed text to keep file small
        clean = [{k: v for k, v in r.items() if k != "transcribed"} for r in results]
        json.dump(clean, f, indent=2, ensure_ascii=False, default=str)
    print(f"[colab_eval] Per-sample: {per_sample}")

    # Summary
    summary_path = output_dir / f"eval_summary_{ts}.json"
    report = {
        "timestamp": ts,
        "dataset": dataset_name,
        "language": language,
        "args": args,
        "summary": summary,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"[colab_eval] Summary: {summary_path}")

    # Markdown report
    report_path = output_dir / f"EVAL_REPORT_{ts}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(_format_report(summary, results, dataset_name, language))
    print(f"[colab_eval] Report: {report_path}")


def _format_report(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    dataset_name: str,
    language: str,
) -> str:
    lines = [
        f"# TTS Accuracy Evaluation Report",
        f"",
        f"- **Dataset**: {dataset_name}",
        f"- **Language**: {language}",
        f"- **Samples**: {summary.get('num_samples', len(results))}",
        f"- **Errors**: {summary.get('num_errors', 0)}",
        f"- **Timestamp**: {_now_tag()}",
        f"",
        f"## Aggregate Metrics",
        f"",
        f"| Metric | Mean | P50 | P90 | P99 | Count |",
        f"|--------|------|-----|-----|-----|-------|",
    ]

    for metric_name, label in [("wer", "WER"), ("cer", "CER"), ("sim", "Speaker SIM"), ("utmos", "UTMOS")]:
        s = summary.get(metric_name, {})
        if s:
            lines.append(
                f"| {label} | {_fmt(s.get('mean', 0))} | {_fmt(s.get('p50', 0))} | "
                f"{_fmt(s.get('p90', 0))} | {_fmt(s.get('p99', 0))} | {s.get('count', 0)} |"
            )
        else:
            lines.append(f"| {label} | N/A | N/A | N/A | N/A | 0 |")

    lines.extend([
        "",
        "## Per-Sample Results",
        "",
        "| # | ID | WER | CER | SIM | UTMOS | Error |",
        "|---|----|-----|-----|-----|-------|-------|",
    ])

    for i, r in enumerate(results):
        err = r.get("error", "")
        lines.append(
            f"| {i} | {r.get('utterance_id', '?')} | {_fmt(r.get('wer', 0))} | "
            f"{_fmt(r.get('cer', 0))} | {_fmt(r.get('sim', 0))} | "
            f"{_fmt(r.get('utmos', 0))} | {err[:40] if err else ''} |"
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--results-dir", required=True,
        help="Output directory from colab_bench_tts.py (contains per_request_*.json + WAVs)",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Root of seed-tts-eval dataset (needed for speaker SIM reference WAVs)",
    )
    parser.add_argument(
        "--num-samples", type=int, default=50,
        help="Number of samples to evaluate (-1 = all)",
    )
    parser.add_argument(
        "--language", default="zh", choices=["zh", "en"],
        help="Language code for ASR and reference WAV lookup",
    )
    parser.add_argument(
        "--skip-sim", action="store_true",
        help="Skip speaker similarity computation (requires speechbrain + ref WAVs)",
    )
    parser.add_argument(
        "--skip-utmos", action="store_true",
        help="Skip UTMOS computation (faster, no utmos2 dependency needed)",
    )

    args = parser.parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    dataset_root = Path(args.dataset).expanduser().resolve() if args.dataset else None

    if not results_dir.is_dir():
        print(f"[colab_eval] ERROR: results dir not found: {results_dir}")
        sys.exit(1)

    if dataset_root and not dataset_root.is_dir():
        print(f"[colab_eval] ERROR: dataset not found: {dataset_root}")
        sys.exit(1)

    print(f"[colab_eval] Results: {results_dir}")
    print(f"[colab_eval] Dataset: {dataset_root or '(none)'}")

    results, summary = run_eval(
        results_dir,
        dataset_root,
        num_samples=args.num_samples,
        language=args.language,
        skip_sim=args.skip_sim,
        skip_utmos=args.skip_utmos,
    )

    save_results(results, summary, results_dir, dataset_name=str(dataset_root or "none"), language=args.language, args=vars(args))

    # Print summary
    print("\n" + "=" * 60)
    print("ACCURACY SUMMARY")
    print("=" * 60)
    s = summary
    for metric_name, label in [("wer", "WER"), ("cer", "CER"), ("sim", "Speaker SIM"), ("utmos", "UTMOS")]:
        m = s.get(metric_name, {})
        if m:
            print(f"  {label:<15} mean={_fmt(m.get('mean', 0))}  P50={_fmt(m.get('p50', 0))}  P90={_fmt(m.get('p90', 0))}")
        else:
            print(f"  {label:<15} N/A")
    print(f"  {'Samples':<15} {s.get('num_samples', 0)} ({s.get('num_errors', 0)} errors)")
    print(f"  {'Output':<15} {results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
