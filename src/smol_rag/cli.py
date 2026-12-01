from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import uvicorn

from smol_rag.config import Settings
from smol_rag.eval.evaluate import evaluate_dataset
from smol_rag.models import QueryMode
from smol_rag.rag import SmolRag


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smol-rag",
        description="SmolRAG v2 — Model-agnostic Hybrid + Knowledge Graph RAG CLI.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to smol_rag.toml config file.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Incrementally ingest/sync documents from docs_dir.")
    p_ingest.add_argument("--docs-dir", type=str, default=None)

    p_rebuild = sub.add_parser("rebuild", help="Wipe index and rebuild from scratch.")
    p_rebuild.add_argument("--docs-dir", type=str, default=None)
    p_rebuild.add_argument("--keep-cache", action="store_true", help="Keep LLM/embedding cache across rebuild.")

    p_query = sub.add_parser("query", help="Query the indexed corpus.")
    p_query.add_argument("text", type=str, help="Question text.")
    p_query.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "vector", "local_kg", "global_kg", "hybrid_kg", "mix", "openapi"],
    )
    p_query.add_argument("--no-cache", action="store_true")
    p_query.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("stats", help="Display index statistics and embedding fingerprint.")

    p_export = sub.add_parser("export-graph", help="Export the knowledge graph to GraphML.")
    p_export.add_argument("output", type=str, help="Output .graphml path.")

    p_snap = sub.add_parser("snapshot", help="Export a compacted single-file SQLite snapshot.")
    p_snap.add_argument("output", type=str, help="Output .db path.")
    p_snap.add_argument("--include-cache", action="store_true", help="Include LLM/embedding cache tables.")

    p_serve = sub.add_parser("serve", help="Run the FastAPI server.")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")

    p_eval = sub.add_parser("eval", help="Benchmark query modes on an evaluation dataset.")
    p_eval.add_argument("--dataset", type=str, default="examples/eval/evaluation_data_set.json")
    p_eval.add_argument("--modes", type=str, default="vector,hybrid_kg,mix")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--votes", type=int, default=1)
    p_eval.add_argument("--output", type=str, default=None)

    return parser


async def _run_async(args: argparse.Namespace) -> int:
    settings = Settings.load(config_path=args.config)
    async with SmolRag(settings) as rag:
        if args.command == "ingest":
            stats = await rag.ingest(docs_dir=args.docs_dir)
            print(json.dumps(stats.model_dump(), indent=2))
            return 0 if stats.failed == 0 else 1

        if args.command == "rebuild":
            stats = await rag.rebuild(docs_dir=args.docs_dir, keep_cache=args.keep_cache)
            print(json.dumps(stats.model_dump(), indent=2))
            return 0 if stats.failed == 0 else 1

        if args.command == "query":
            mode: QueryMode = args.mode
            res = await rag.query(args.text, mode=mode, use_cache=not args.no_cache)
            if args.as_json:
                print(json.dumps(res.model_dump(), indent=2))
            else:
                print(res.answer)
                if res.citations:
                    print("\nSources:")
                    for c in res.citations:
                        print(f"  - [{c.source_path} § {c.section_path}] (score={c.score:.3f})")
                print(
                    f"\n[mode={res.mode_used} | latency={res.latency_ms:.0f}ms | "
                    f"tokens={res.usage.input_tokens}in/{res.usage.output_tokens}out | cached={res.cached}]"
                )
            return 0

        if args.command == "stats":
            print(json.dumps(await rag.stats(), indent=2))
            return 0

        if args.command == "export-graph":
            out = await rag.export_graphml(args.output)
            print(f"Exported GraphML to {out}")
            return 0

        if args.command == "snapshot":
            out = await rag.snapshot(args.output, include_cache=args.include_cache)
            print(f"Exported SQLite snapshot to {out}")
            return 0

        if args.command == "eval":
            modes: list[QueryMode] = [m.strip() for m in args.modes.split(",") if m.strip()]  # type: ignore[assignment]
            report = await evaluate_dataset(
                rag,
                args.dataset,
                modes=modes,
                limit=args.limit,
                votes=args.votes,
            )
            if args.output:
                Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
            compact = {
                mode: {k: v for k, v in data.items() if k != "items"}
                for mode, data in report["modes"].items()
            }
            print(json.dumps({"dataset_size": report["dataset_size"], "modes": compact}, indent=2))
            return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        if args.config:
            os.environ["SMOL_RAG_CONFIG"] = args.config
        uvicorn.run(
            "smol_rag.api.main:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    sys.exit(main())
