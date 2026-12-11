"""Stage 2A benchmark: Per-language ASR evaluation on FLEURS (en, hi, te) + synthetic code-switching."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from jiwer import cer, wer

from engine.asr import MultilingualASR, detect_language_and_codeswitch, normalize_asr_text
from ml.config import PROJECT_ROOT, load_datasets_config, load_train_config
from ml.datasets.fleurs import stream_fleurs_audio_samples


def evaluate_language(
    asr: MultilingualASR,
    short_lang: str,
    fleurs_config: str,
    max_samples: int,
    force_language_hint: bool = True,
) -> dict[str, Any]:
    """Evaluate ASR WER, CER, and CPU latency on a single FLEURS language subset."""
    samples = stream_fleurs_audio_samples(fleurs_config, split="test", max_samples=max_samples)
    refs: list[str] = []
    hyps: list[str] = []
    audio_secs = 0.0
    infer_secs = 0.0
    correct_lid = 0

    for item in samples:
        arr = np.asarray(item["audio"]["array"], dtype=np.float32)
        sr = int(item["audio"]["sampling_rate"])
        audio_secs += len(arr) / max(sr, 1)

        t0 = time.perf_counter()
        out = asr.transcribe(
            arr,
            language=short_lang if force_language_hint else None,
            vad_filter=False,
            beam_size=2,
        )
        infer_secs += time.perf_counter() - t0

        ref_norm = normalize_asr_text(item["transcription"])
        hyp_norm = normalize_asr_text(out["full_text"])
        if not ref_norm:
            continue
        refs.append(ref_norm)
        hyps.append(hyp_norm if hyp_norm else " ")
        if out["detected_language"] == short_lang:
            correct_lid += 1

    lang_wer = float(wer(refs, hyps)) if refs else 1.0
    lang_cer = float(cer(refs, hyps)) if refs else 1.0
    rtf = float(infer_secs / max(audio_secs, 1e-6))
    return {
        "language": short_lang,
        "fleurs_config": fleurs_config,
        "num_samples": len(refs),
        "wer": round(lang_wer, 4),
        "cer": round(lang_cer, 4),
        "lid_accuracy": round(correct_lid / max(len(refs), 1), 4),
        "audio_seconds": round(audio_secs, 2),
        "inference_seconds": round(infer_secs, 2),
        "rtf": round(rtf, 4),
    }


def evaluate_synthetic_codeswitch(
    asr: MultilingualASR,
    indic_lang: str,
    indic_config: str,
    num_pairs: int = 5,
) -> dict[str, Any]:
    """Benchmark concatenated Indic + English FLEURS segments without a fixed language hint."""
    indic_samples = stream_fleurs_audio_samples(indic_config, split="test", max_samples=num_pairs)
    en_samples = stream_fleurs_audio_samples("en_us", split="test", max_samples=num_pairs)

    pairs = min(len(indic_samples), len(en_samples))
    refs: list[str] = []
    hyps: list[str] = []
    cs_detected = 0

    for i in range(pairs):
        a1 = np.asarray(indic_samples[i]["audio"]["array"], dtype=np.float32)
        a2 = np.asarray(en_samples[i]["audio"]["array"], dtype=np.float32)
        gap = np.zeros(int(0.3 * 16000), dtype=np.float32)
        mixed = np.concatenate([a1, gap, a2])

        out = asr.transcribe(mixed, language=None, vad_filter=False, beam_size=2)
        ref = normalize_asr_text(f"{indic_samples[i]['transcription']} {en_samples[i]['transcription']}")
        hyp = normalize_asr_text(out["full_text"])
        refs.append(ref)
        hyps.append(hyp if hyp else " ")

        lid = detect_language_and_codeswitch(out["full_text"], whisper_lang=out["detected_language"])
        if lid["is_code_switched"]:
            cs_detected += 1

    return {
        "pair": f"{indic_lang}+en",
        "num_pairs": pairs,
        "wer": round(float(wer(refs, hyps)), 4) if refs else 1.0,
        "cer": round(float(cer(refs, hyps)), 4) if refs else 1.0,
        "codeswitch_detection_rate": round(cs_detected / max(pairs, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark faster-whisper on FLEURS (en, hi, te).")
    parser.add_argument("--max-samples", type=int, default=12, help="Samples per language.")
    parser.add_argument("--model-size", type=str, default=None, help="Override Whisper model size.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "docs" / "asr_fleurs_eval.json",
    )
    args = parser.parse_args()

    fleurs_langs: dict[str, str] = load_datasets_config()["datasets"]["fleurs"]["languages"]
    train_cfg = load_train_config("t4" if args.device == "cuda" else "cpu")
    mlflow.set_tracking_uri(train_cfg["experiment"]["mlflow_tracking_uri"])
    mlflow.set_experiment("podcast-asr-fleurs")

    asr = MultilingualASR(model_size=args.model_size, device=args.device)
    print(f"[asr-eval] Loaded faster-whisper '{asr.model_size}' ({asr.compute_type}) on {asr.device}", flush=True)

    per_language: list[dict[str, Any]] = []
    with mlflow.start_run(run_name=f"fleurs_{asr.model_size}_{asr.compute_type}"):
        mlflow.log_params({"model_size": asr.model_size, "compute_type": asr.compute_type, "max_samples": args.max_samples})
        for short_lang, fleurs_cfg in fleurs_langs.items():
            print(f"[asr-eval] Evaluating {short_lang} ({fleurs_cfg})...", flush=True)
            res = evaluate_language(asr, short_lang, fleurs_cfg, max_samples=args.max_samples)
            per_language.append(res)
            mlflow.log_metrics(
                {
                    f"{short_lang}_wer": res["wer"],
                    f"{short_lang}_cer": res["cer"],
                    f"{short_lang}_rtf": res["rtf"],
                }
            )
            print(f"[asr-eval] {short_lang}: WER={res['wer']:.3f}, CER={res['cer']:.3f}, RTF={res['rtf']:.2f}", flush=True)

        codeswitch_results = [
            evaluate_synthetic_codeswitch(asr, "hi", "hi_in", num_pairs=min(5, args.max_samples)),
            evaluate_synthetic_codeswitch(asr, "te", "te_in", num_pairs=min(5, args.max_samples)),
        ]
        for cs in codeswitch_results:
            tag = cs["pair"].replace("+", "_")
            mlflow.log_metrics({f"cs_{tag}_wer": cs["wer"], f"cs_{tag}_cer": cs["cer"]})
            print(
                f"[asr-eval] CodeSwitch {cs['pair']}: WER={cs['wer']:.3f}, CER={cs['cer']:.3f}, "
                f"CS_detected={cs['codeswitch_detection_rate']:.2f}",
                flush=True,
            )

    report = {
        "model_size": asr.model_size,
        "compute_type": asr.compute_type,
        "device": asr.device,
        "per_language": per_language,
        "synthetic_codeswitch": codeswitch_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[asr-eval] Saved report to {args.output}")


if __name__ == "__main__":
    main()
