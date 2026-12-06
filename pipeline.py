#!/usr/bin/env python3
"""
Continual Knowledge Graph Construction from Meeting Audio
=========================================================

Main pipeline orchestrator.

Usage:
    # Process a single meeting (text transcript)
    python pipeline.py --input meeting1.txt --meeting-id "staff_meeting_jan"

    # Process a single meeting (SRT from whisper-diarization)
    python pipeline.py --input meeting1.srt --meeting-id "staff_meeting_jan"

    # Process multiple meetings sequentially (continual mode)
    python pipeline.py --input meeting1.txt meeting2.txt meeting3.txt

    # Use flat file graph instead of Neo4j (for development)
    python pipeline.py --input meeting1.txt --no-neo4j

    # Use mock extractor (no API key needed, for testing pipeline flow)
    python pipeline.py --input meeting1.txt --extractor mock
    
    # Use DHGAT extractor
    python pipeline.py --input meeting1.txt --extractor dhgat --dhgat-ckpt runs/best.pt
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

from utils.env import load_env
load_env()  # populate os.environ from .env before defaults are computed

from utils.models import Triple, MeetingTranscript
from preprocessing.transcript_parser import parse_transcript
from preprocessing.chunking import chunk_transcript
from preprocessing.entity_resolution import EntityResolver
from preprocessing.speaker_naming import (
    resolve_speakers, apply_speaker_names, drop_placeholder_triples, load_rosters,
)
from extractors.llm_extractor import LLMExtractor, MockLLMExtractor, DEFAULT_MODEL
from graph.neo4j_graph import KnowledgeGraph, FlatFileGraph


def process_meeting(
    transcript: MeetingTranscript,
    extractor,
    resolver: EntityResolver,
    graph,
    window_size: int = 15,
    overlap: int = 5,
    drop_placeholders: bool = True,
    meeting_date: str = "",
    on_progress=None,
) -> List[Triple]:
    """
    Process a single meeting through the full pipeline.

    Returns the list of resolved triples that were inserted. With graph=None
    nothing is written and the resolved triples are returned for the caller
    to write (the upload job writes them in one transaction).
    on_progress(stage, done, total), if given, reports "extract" per window
    and "resolve" once; it may raise to stop the run (a cancelled job).
    """
    meeting_id = transcript.meeting_id
    print(f"\n{'='*60}")
    print(f"Processing meeting: {meeting_id}"
          + (f" ({meeting_date})" if meeting_date else ""))
    print(f"  Utterances: {len(transcript.utterances)}")
    print(f"  Duration: {transcript.duration:.1f}s")
    print(f"{'='*60}")

    # Step 1: Chunk into windows
    windows = chunk_transcript(transcript, window_size=window_size, overlap=overlap)
    print(f"\n[1/4] Chunked into {len(windows)} windows "
          f"(size={window_size}, overlap={overlap})")

    # Step 2: Extract triples
    print(f"\n[2/4] Extracting triples...")
    if on_progress is None:
        raw_triples = extractor.extract_meeting(windows, meeting_date=meeting_date)
    else:
        on_progress("extract", 0, len(windows))
        raw_triples = extractor.extract_meeting(
            windows, meeting_date=meeting_date,
            on_window=lambda done, total, _n: on_progress("extract", done, total))
    print(f"  Raw triples extracted: {len(raw_triples)}")

    # Any speaker the naming step could not identify is still a bare
    # diarization label, which is not a real entity.
    if drop_placeholders:
        raw_triples = drop_placeholder_triples(raw_triples)

    if not raw_triples:
        print("  No triples found. Skipping this meeting.")
        return []

    # Step 3: Entity resolution
    print(f"\n[3/4] Resolving entities...")
    resolved_triples = resolver.resolve_triples(raw_triples)
    print(f"  After resolution: {len(resolved_triples)} triples "
          f"(deduped {len(raw_triples) - len(resolved_triples)})")
    if on_progress is not None:
        on_progress("resolve", len(resolved_triples), len(raw_triples))

    if graph is None:
        return resolved_triples

    # Step 4: Insert into graph
    print(f"\n[4/4] Inserting into knowledge graph...")
    graph.insert_triples(resolved_triples, meeting_id=meeting_id,
                         meeting_date=meeting_date)

    # Print summary
    stats = graph.get_graph_stats()
    print(f"\n  Graph state: {stats.get('total_entities', '?')} entities, "
          f"{stats.get('total_relations', '?')} relations")

    return resolved_triples


def run_meeting(
    transcript: MeetingTranscript,
    extractor,
    resolver: EntityResolver,
    graph,
    *,
    speaker_map=None,
    resolve_names: bool = False,
    roster=None,
    llm_model: str = "",
    api_key: str = "",
    api_base: str = "",
    window_size: int = 15,
    overlap: int = 5,
    drop_placeholders: bool = True,
    meeting_date: str = "",
    triples_path=None,
    on_progress=None,
) -> List[Triple]:
    """
    One meeting, the same way for the CLI and the upload job (Gate 1's
    run_meeting): name the speakers, process_meeting, save the triples JSON.

    - speaker_map: a {label: name} mapping a person confirmed. Applied as
      given; no naming call is made.
    - resolve_names: otherwise, the CLI's one-call naming (resolve_speakers).
    - graph=None: stop after resolution and return the triples unwritten.
    - triples_path: where to save the triples JSON, if anywhere.
    """
    if speaker_map:
        renamed = apply_speaker_names(transcript, speaker_map)
        print(f"\n[0/4] Speaker names confirmed by a person: {len(speaker_map)} labels, "
              f"{renamed} utterances renamed")
    elif resolve_names:
        print(f"\n[0/4] Resolving speaker names for {transcript.meeting_id}...")
        resolve_speakers(
            transcript,
            model=llm_model,
            api_key=api_key,
            base_url=api_base,
            roster=roster,
        )

    triples = process_meeting(
        transcript=transcript,
        extractor=extractor,
        resolver=resolver,
        graph=graph,
        window_size=window_size,
        overlap=overlap,
        drop_placeholders=drop_placeholders,
        meeting_date=meeting_date,
        on_progress=on_progress,
    )

    if triples_path is not None:
        save_triples_json(triples, str(triples_path))
    return triples


def save_triples_json(triples: List[Triple], output_path: str):
    """Save extracted triples to JSON for inspection/evaluation."""
    data = [t.to_dict() for t in triples]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"  Triples saved to {output_path}")


def build_extractor(args):
    """Build the appropriate extractor based on CLI args."""
    if args.extractor == "mock":
        print("[Extractor] Using MockLLMExtractor (no API needed)")
        return MockLLMExtractor()

    elif args.extractor == "llm":
        print(f"[Extractor] Using LLM: {args.llm_model}")
        print(f"[Extractor] Mode: {'constrained (schema enums)' if args.constrained else 'freeform'}")
        print(f"[Extractor] Pacing: {args.request_delay}s between windows")
        return LLMExtractor(
            model=args.llm_model,
            api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
            base_url=args.api_base or os.getenv("OPENAI_BASE_URL"),
            constrained=args.constrained,
            request_delay=args.request_delay,
        )

    elif args.extractor == "dhgat":
        from extractors.dhgat_extractor import DHGATExtractor
        print(f"[Extractor] Using DHGAT from {args.dhgat_repo}")
        ext = DHGATExtractor(
            repo_path=args.dhgat_repo,
            ckpt_path=args.dhgat_ckpt,
        )
        if not ext.load():
            print("[FATAL] DHGAT failed to load. Falling back to mock.")
            return MockLLMExtractor()
        return ext

    else:
        raise ValueError(f"Unknown extractor: {args.extractor}")


class Neo4jUnavailable(SystemExit):
    """Neo4j was asked for and could not be reached. Exits non-zero.

    There used to be a silent fallback to a flat-file graph here, which exited
    0 with nothing written to Neo4j. A flat-file run must be asked for with
    --no-neo4j."""

    def __init__(self, uri: str):
        super().__init__(
            f"[FATAL] Could not connect to Neo4j at {uri}. Nothing was written. "
            f"Start the container (docker start capstone-neo4j) and check NEO4J_URI / "
            f"NEO4J_PASSWORD in .env, or pass --no-neo4j for a flat-file run.")
        self.uri = uri


def build_graph(args):
    """Build the appropriate graph backend. Fails loudly if Neo4j is unreachable."""
    if args.no_neo4j:
        graph = FlatFileGraph(output_dir=args.output_dir)
        graph.connect()
    else:
        graph = KnowledgeGraph(
            uri=args.neo4j_uri,
            user=args.neo4j_user,
            password=args.neo4j_password,
        )
        if not graph.connect():
            raise Neo4jUnavailable(args.neo4j_uri)

    graph.setup_constraints()
    return graph


def _is_measured_uri(uri: str) -> bool:
    """The measured (frozen) graph lives on bolt port 7687 (capstone-neo4j)."""
    from urllib.parse import urlparse
    try:
        return (urlparse(uri).port or 7687) == 7687
    except ValueError:
        return True


def check_run_allowed(args, meeting_ids) -> None:
    """Guards that keep a CLI run away from the frozen graph's numbers.

    - Output never goes to output/ (or any other frozen input): new and
      reprocessed meetings get their own folder.
    - Against the measured graph (bolt 7687): no --clear-graph, and none of
      the 5 frozen meeting ids may be written. Reprocessing them happens on
      the demo copy only.
    """
    from app.backend import config as track_a, guards
    guards.check_output_path(args.output_dir)
    if args.no_neo4j:
        return
    if _is_measured_uri(args.neo4j_uri):
        if args.clear_graph:
            raise SystemExit("[FATAL] --clear-graph refused: the URI is the measured graph "
                             f"({args.neo4j_uri}).")
        frozen = sorted(set(m for m in meeting_ids if m) & set(track_a.FROZEN_MEETINGS))
        if frozen:
            raise SystemExit(f"[FATAL] {', '.join(frozen)} are frozen meetings and the URI is the "
                             f"measured graph ({args.neo4j_uri}). Reprocess them on the demo copy.")


def main():
    parser = argparse.ArgumentParser(
        description="Continual KG Construction from Meeting Audio"
    )

    # Input
    parser.add_argument(
        "--input", "-i", nargs="+", required=True,
        help="Transcript file(s) to process. Supports .txt, .srt, .json"
    )
    parser.add_argument(
        "--meeting-id", nargs="+", default=None,
        help="Meeting ID(s) for the input files. Defaults to filename."
    )

    # Extractor
    parser.add_argument(
        "--extractor", choices=["llm", "dhgat", "mock"], default="llm",
        help="Which triple extractor to use (default: llm)"
    )
    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL", DEFAULT_MODEL),
                        help=f"LLM for extraction (default: {DEFAULT_MODEL}). "
                             f"The API endpoint is derived from the model name.")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--request-delay", type=float,
                        default=float(os.getenv("LLM_REQUEST_DELAY", "5.0")),
                        help="Seconds between extraction calls. Default 5.0 suits "
                             "a free tier (~12 RPM). On a paid tier use 0.1-0.5; "
                             "429s are retried with backoff regardless.")

    # Taxonomy constraint. Constrained is the default: freeform extraction
    # produced 4% taxonomy adherence on meeting_001, which is unusable as
    # training labels. --freeform keeps the original path for comparison.
    constraint = parser.add_mutually_exclusive_group()
    constraint.add_argument("--constrained", dest="constrained", action="store_true",
                            default=True,
                            help="Force relations/types to the taxonomy via JSON-schema enums (default)")
    constraint.add_argument("--freeform", dest="constrained", action="store_false",
                            help="Original unconstrained prompt; the model may invent relations")
    parser.add_argument("--dhgat-repo", default="./capstone_dialouge-re")
    parser.add_argument("--dhgat-ckpt", default=None)

    # Graph
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Use flat file graph instead of Neo4j")
    parser.add_argument("--neo4j-uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--neo4j-user", default=os.getenv("NEO4J_USER", "neo4j"))
    # Deprecated: set NEO4J_PASSWORD in .env or the environment; an argument
    # shows in the process list.
    parser.add_argument("--neo4j-password", default=os.getenv("NEO4J_PASSWORD", "capstone123"),
                        help=argparse.SUPPRESS)

    # Speaker naming. Diarization emits anonymous SPEAKER_n labels, which
    # the extractor otherwise turns into PERSON entities — 43% of triples
    # in the first five-meeting run. Resolving them is the default.
    parser.add_argument("--no-resolve-speakers", dest="resolve_speakers",
                        action="store_false", default=True,
                        help="Skip mapping SPEAKER_n to the names spoken in the dialogue")
    parser.add_argument("--keep-placeholders", dest="drop_placeholders",
                        action="store_false", default=True,
                        help="Keep triples anchored to unresolved speaker labels")
    parser.add_argument("--roster", default="data/rosters.json",
                        help="JSON of {meeting_id: [attendee names]}. Constrains "
                             "speaker naming to a closed set, the way a calendar "
                             "invite would. Pass '' to disable.")
    parser.add_argument("--meeting-dates", default="data/meeting_dates.json",
                        help="JSON of {meeting_id: {date: YYYY-MM-DD}}. Gives the "
                             "graph metric time (stated_at) and lets the extractor "
                             "resolve relative deadlines. Pass '' to disable.")

    # Chunking
    parser.add_argument("--window-size", type=int, default=15)
    parser.add_argument("--overlap", type=int, default=5)

    # Output
    # output/ holds the frozen graph's triples, coverage and adherence files
    # (the paper numbers); a run never writes there. Default: a fresh folder.
    parser.add_argument("--output-dir", default=None,
                        help="Directory for output files (default: "
                             "results/track_a/cli_runs/<UTC time>/; never output/)")
    parser.add_argument("--clear-graph", action="store_true",
                        help="Clear the graph before processing (refused on the measured graph)")

    args = parser.parse_args()
    if args.output_dir is None:
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = os.path.join("results", "track_a", "cli_runs", stamp)
    check_run_allowed(args, args.meeting_id or [])
    os.makedirs(args.output_dir, exist_ok=True)

    # Rosters feed two things: the closed set for speaker naming, and the
    # canonical spellings the resolver collapses ASR name variants onto.
    rosters = load_rosters(args.roster) if args.resolve_speakers else {}
    if rosters:
        print(f"[Rosters] Loaded attendee lists for {len(rosters)} meetings "
              f"from {args.roster}")
    all_attendees = sorted({n for names in rosters.values() for n in names})

    # Meeting dates: {meeting_id: "YYYY-MM-DD"}. Missing file or entry is
    # never fatal — the graph just stays ordinal for that meeting.
    meeting_dates = {}
    if args.meeting_dates and os.path.exists(args.meeting_dates):
        try:
            with open(args.meeting_dates, encoding="utf-8") as f:
                raw_dates = json.load(f)
            meeting_dates = {
                k: v["date"] for k, v in raw_dates.items()
                if isinstance(v, dict) and v.get("date")
            }
            print(f"[Dates] Loaded meeting dates for {len(meeting_dates)} meetings "
                  f"from {args.meeting_dates}")
        except (json.JSONDecodeError, OSError, KeyError) as e:
            print(f"[WARN] Could not read meeting dates: {e}")

    # Build components
    extractor = build_extractor(args)
    resolver = EntityResolver(roster_names=all_attendees)
    graph = build_graph(args)

    if args.clear_graph:
        graph.clear_all()

    # Process each meeting sequentially
    meeting_ids = args.meeting_id or [None] * len(args.input)
    if len(meeting_ids) < len(args.input):
        meeting_ids.extend([None] * (len(args.input) - len(meeting_ids)))

    all_triples = {}

    for filepath, mid in zip(args.input, meeting_ids):
        # Parse transcript
        transcript = parse_transcript(filepath, meeting_id=mid or "")
        # The id may come from the file name; check it before anything is written.
        check_run_allowed(args, [transcript.meeting_id])
        if not transcript.utterances:
            print(f"[WARN] No utterances found in {filepath}. Skipping.")
            continue

        # Name the speakers before chunking, so the extractor prompt
        # carries real names rather than diarization labels; then process
        # and save. Same function as the upload job (run_meeting).
        triples = run_meeting(
            transcript, extractor, resolver, graph,
            resolve_names=args.resolve_speakers,
            roster=rosters.get(transcript.meeting_id),
            llm_model=args.llm_model,
            api_key=args.api_key or os.getenv("OPENAI_API_KEY", ""),
            api_base=args.api_base or os.getenv("OPENAI_BASE_URL", ""),
            window_size=args.window_size,
            overlap=args.overlap,
            drop_placeholders=args.drop_placeholders,
            meeting_date=meeting_dates.get(transcript.meeting_id, ""),
            triples_path=os.path.join(args.output_dir, f"triples_{transcript.meeting_id}.json"),
        )
        all_triples[transcript.meeting_id] = triples

    # Final summary
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"Meetings processed: {len(all_triples)}")
    total = sum(len(t) for t in all_triples.values())
    print(f"Total triples extracted: {total}")
    print(f"Graph stats: {graph.get_graph_stats()}")
    print(f"Entity resolver stats: {resolver.get_stats()}")

    # Extraction coverage. Reported separately from adherence because they
    # answer different questions: adherence is "are the labels legal",
    # coverage is "did we actually look at the whole meeting".
    if hasattr(extractor, "coverage_report"):
        cov = extractor.coverage_report()
        print(f"\nExtraction coverage: {cov['windows_extracted']}/{cov['windows_total']} "
              f"windows ({cov['coverage_pct']}%), "
              f"{cov['windows_failed']} failed, {cov['windows_empty']} yielded no triples")
        if cov["windows_failed"]:
            print(f"  *** {cov['windows_failed']} window(s) were never extracted. "
                  f"That content is missing from the graph. Re-run to recover it.")
        cov_path = os.path.join(args.output_dir, "coverage.json")
        with open(cov_path, "w", encoding="utf-8") as f:
            json.dump(cov, f, indent=2)

    # Taxonomy adherence — the gating metric for using these triples as
    # training labels downstream.
    if hasattr(extractor, "adherence_report"):
        report = extractor.adherence_report()
        print(f"\nTaxonomy adherence [{report['mode']}]: "
              f"{report['adherence_pct']}% "
              f"({report['triples_seen'] - report['off_taxonomy_count']}"
              f"/{report['triples_seen']} relations in taxonomy)")
        if report["off_taxonomy_labels"]:
            print(f"  Off-taxonomy labels: {report['off_taxonomy_labels']}")
        report_path = os.path.join(args.output_dir, f"adherence_{report['mode']}.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"  Adherence report saved to {report_path}")

    print(f"Output directory: {args.output_dir}")

    graph.close()


if __name__ == "__main__":
    main()
