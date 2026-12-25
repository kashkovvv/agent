import argparse
from pathlib import Path

from agent.cli import Console
from agent.llm import OpenAICompatLLM
from agent.progress import observer
from skills.notes import NotesJob


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Конспект по публичной ссылке или локальному файлу"
    )
    parser.add_argument("source")
    parser.add_argument("--reference")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    job = NotesJob(args.workspace, OpenAICompatLLM(args.model), args.source, args.reference)
    print("Текст и кадры выбранных материалов будут переданы модели", args.model)
    token = observer.set(Console(False))
    try:
        print(job.run())
    finally:
        observer.reset(token)
    return 0 if job.result.get("pdf") else 1


if __name__ == "__main__":
    raise SystemExit(main())
