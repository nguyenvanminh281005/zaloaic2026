"""Default CLI and Python entrypoint for the LangChain ReAct agent."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.react_agent import run_react_pipeline


def run_pipeline(data_dir, result_dir, config_path=None, limit_questions=None,
                 question_ids=None, llm_engine=None):
    # Retain the existing caller signature. Model/key configuration is environment-only.
    return run_react_pipeline(data_dir, result_dir, limit_questions, question_ids, model=llm_engine)


def main():
    parser = argparse.ArgumentParser(description="DataMate LangChain ReAct + Gemma 4 via Gemini API")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"))
    parser.add_argument("--result-dir", type=Path, default=Path("/result"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--config", type=Path, help="Legacy compatibility; model/key are read only from environment")
    args = parser.parse_args()
    run_pipeline(args.data_dir, args.result_dir, args.config, args.limit)


if __name__ == "__main__":
    main()
