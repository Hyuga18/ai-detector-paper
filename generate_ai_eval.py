"""Generate a small frontier-model (Gemini) AI test set for `student_l2` and `academic_stem`.

Cells (all sources are `>= 150`-word human docs from `calibration_pool.jsonl` `locked_ood_test`, never `cal`):
  - ellipse_plain:          AI essay on a held-out ELLIPSE prompt, plain instruction.
  - ellipse_ell_style:      same, but "write like a grade 8-12 English-language-learner student".
  - academic_abstract:      AI abstract on a held-out arXiv/PubMed topic. The pool stores no titles, so the
                            topic is the first sentence of the held-out human abstract.
  - ellipse_polished_human: a held-out human ELLIPSE essay lightly polished by the model
                            ("fix grammar and improve clarity"), to measure flags on AI-edited human text.

Every row records model id, prompt, temperature and UTC timestamp. Rows are appended one at a time
(checkpoint), so a rerun resumes. Without `GEMINI_API_KEY` the script exits cleanly and writes nothing.
On an API error it stops, keeps the rows already written, and prints counts per cell.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

import pandas as pd

ROOT = Path(__file__).resolve().parent
CAL_POOL_PATH = ROOT / "data" / "calibration_pool.jsonl"
OUT_PATH = ROOT / "data" / "ai_eval_gemini.jsonl"
# 2026-12-08: 3.7/3.8-flash returned 503/504, 2.5-flash is retired, and the free tier allows only 20
# gemini-3.5-flash requests/day, so the default is 3.5-flash-lite (record per row says which model wrote it).
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 1.0
N_PER_CELL = 150
SEED = 13

CELLS = ("ellipse_plain", "ellipse_ell_style", "academic_abstract", "ellipse_polished_human")
RECORD_KEYS = (
    "id", "cell", "label", "stratum", "domain", "source_human_id", "ellipse_prompt", "target_words",
    "model", "model_version", "temperature", "prompt", "generated_at", "finish_reason", "text",
)


def _first_sentence(text: str, max_words: int = 40) -> str:
    sent = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    return " ".join(sent.split()[:max_words])


def _essay_prompt(topic: str, target_words: int, *, ell_style: bool) -> str:
    style = (
        " Write it the way a grade 8-12 English-language-learner student would write it in class:"
        " simple vocabulary, a personal student voice, and the small grammar mistakes such a student makes."
        if ell_style
        else ""
    )
    return (
        f'Write an essay of about {target_words} words for a school assignment on the topic "{topic}".'
        f"{style} Return only the essay text, with no title."
    )


def build_jobs(pool: pd.DataFrame, *, n_per_cell: int = N_PER_CELL, seed: int = SEED) -> list[dict]:
    """Deterministically sample held-out human sources and build one generation job per row."""
    held = pool[(pool["split"] == "locked_ood_test") & (pool["word_count"] >= 150)]
    ell = held[held["stratum"] == "student_l2"].sample(frac=1.0, random_state=seed).head(n_per_cell)
    aca = held[held["stratum"] == "academic_stem"].sample(frac=1.0, random_state=seed).head(n_per_cell)

    jobs: list[dict] = []
    for cell in ("ellipse_plain", "ellipse_ell_style", "ellipse_polished_human"):
        for row in ell.itertuples(index=False):
            target = int(row.word_count)
            if cell == "ellipse_polished_human":
                prompt = (
                    "Fix the grammar and improve the clarity of the following student essay. Keep its meaning, "
                    "structure and length. Return only the revised essay.\n\n" + str(row.clean_text)
                )
            else:
                prompt = _essay_prompt(str(row.prompt), target, ell_style=cell == "ellipse_ell_style")
            jobs.append({
                "id": f"gemini:{cell}:{row.id}",
                "cell": cell,
                "label": "ai_polished_human" if cell == "ellipse_polished_human" else "ai_generated",
                "stratum": "student_l2",
                "domain": str(row.domain),
                "source_human_id": str(row.id),
                "ellipse_prompt": str(row.prompt),
                "target_words": target,
                "prompt": prompt,
            })
    for row in aca.itertuples(index=False):
        target = int(row.word_count)
        field = str(row.primary_category or row.domain)
        jobs.append({
            "id": f"gemini:academic_abstract:{row.id}",
            "cell": "academic_abstract",
            "label": "ai_generated",
            "stratum": "academic_stem",
            "domain": str(row.domain),
            "source_human_id": str(row.id),
            "ellipse_prompt": None,
            "target_words": target,
            "prompt": (
                f"Write the abstract of a research paper in the field '{field}', about {target} words long, "
                f"on this topic: {_first_sentence(str(row.clean_text))} Return only the abstract text."
            ),
        })
    # Interleave cells so a run stopped by rate limits still covers every cell evenly.
    pos: dict[str, int] = {}
    rank = []
    for j in jobs:
        rank.append(pos.get(j["cell"], 0))
        pos[j["cell"]] = rank[-1] + 1
    return [j for _, j in sorted(zip(rank, jobs), key=lambda rj: (rj[0], CELLS.index(rj[1]["cell"])))]


def make_record(
    job: dict, text: str, *, model: str, temperature: float, generated_at: str, model_version: str | None = None,
    finish_reason: str | None = None,
) -> dict:
    return {
        **job, "model": model, "model_version": model_version or model, "temperature": temperature,
        "generated_at": generated_at, "finish_reason": finish_reason, "text": text,
    }


def truncate_torn_tail(path: Path) -> None:
    """Cut a half-written last line (interrupted run) so the next append starts on a fresh line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def run_jobs(todo: list[dict], generate, out: Path, *, workers: int, model: str, temperature: float) -> int:
    """Run `generate(job) -> (job, text, model_version, finish_reason)` in a pool, appending every success.

    The first API error stops new work (pending jobs are cancelled); finished successes are still written.
    Returns 1 if any job failed, else 0.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    truncate_torn_tail(out)
    failed: Exception | None = None
    ex = ThreadPoolExecutor(max_workers=workers)
    futures = [ex.submit(generate, j) for j in todo]
    with out.open("a", encoding="utf-8") as fh:  # only this thread writes
        for i, fut in enumerate(as_completed(futures), 1):
            if fut.cancelled():
                continue
            try:
                job, text, model_version, finish_reason = fut.result()
            except Exception as exc:  # rate limit / API error: stop submitting, keep what finished
                if failed is None:
                    failed = exc
                    for f in futures:
                        f.cancel()
                continue
            if not text or finish_reason not in (None, "STOP"):
                print(f"[gemini] skipped {job['id']} (finish_reason={finish_reason}, empty={not text})")
                continue
            rec = make_record(
                job, text, model=model, model_version=model_version, temperature=temperature,
                generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), finish_reason=finish_reason,
            )
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(f"[gemini] {i}/{len(todo)}", flush=True)
    ex.shutdown()
    if failed is not None:
        print(
            f"[gemini] stopped on API error ({type(failed).__name__} {getattr(failed, 'code', '')} "
            f"{getattr(failed, 'status', '')}); finished rows kept"
        )
        return 1
    return 0


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            done.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue  # a torn last line from an interrupted run is regenerated
    return done


def _cell_counts(path: Path) -> dict[str, int]:
    counts = {c: 0 for c in CELLS}
    for doc_id in completed_ids(path):
        counts[doc_id.split(":")[1]] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--env-file", type=Path, default=ROOT / ".env")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--n-per-cell", type=int, default=N_PER_CELL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=10.0, help="max requests per minute")
    ap.add_argument("--timeout-s", type=int, default=240)
    args = ap.parse_args(argv)

    from dotenv import load_dotenv

    if args.env_file.exists():
        load_dotenv(args.env_file)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set (.env missing or empty); no data generated.")
        return 0

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=args.timeout_s * 1000))
    jobs = build_jobs(pd.read_json(CAL_POOL_PATH, lines=True), n_per_cell=args.n_per_cell)
    done = completed_ids(args.out)
    todo = [j for j in jobs if j["id"] not in done]
    print(f"[gemini] {len(done)} rows already done, {len(todo)} to generate with {args.model}")
    lock = threading.Lock()
    next_slot = [0.0]

    def throttle() -> None:  # stay under the free-tier requests-per-minute limit
        with lock:
            wait = next_slot[0] - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            next_slot[0] = max(next_slot[0], time.monotonic()) + 60.0 / args.rpm

    def generate(job: dict) -> tuple[dict, str, str, str | None]:
        throttle()
        resp = client.models.generate_content(
            model=args.model,
            contents=job["prompt"],
            config=types.GenerateContentConfig(temperature=args.temperature),
        )
        cands = resp.candidates or []
        finish = cands[0].finish_reason if cands else None
        finish = getattr(finish, "name", None) or (None if finish is None else str(finish))
        return job, (resp.text or "").strip(), str(resp.model_version or args.model), finish

    code = run_jobs(todo, generate, args.out, workers=args.workers, model=args.model, temperature=args.temperature)
    print("[gemini] rows per cell:", json.dumps(_cell_counts(args.out)))
    return code


if __name__ == "__main__":
    sys.exit(main())
