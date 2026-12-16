import argparse
from pathlib import Path

import uvicorn

from agent.web.server import DIST, create_app
from agent.workspaces import default_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный Harness Workspace")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--workspace", type=Path, help="Разрешить чтение файлов из этой папки")
    parser.add_argument(
        "--runtime-root", type=Path, help="Папка отдельных проектов для pytest (Linux, bwrap)"
    )
    args = parser.parse_args()
    if args.runtime_root and not args.runtime_root.is_dir():
        parser.error("Родительская папка проектов не найдена")
    if args.workspace and not args.workspace.is_dir():
        parser.error("Рабочая папка не найдена")
    if not DIST.is_dir():
        parser.error("Сначала выполните npm --prefix web run build")
    uvicorn.run(
        create_app(
            args.workspace.resolve() if args.workspace else None,
            args.runtime_root.resolve() if args.runtime_root else default_root(),
        ),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
