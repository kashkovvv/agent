import argparse
from pathlib import Path

import uvicorn

from agent.web.server import DIST, create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный Harness Workspace")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--workspace", type=Path, help="Разрешить чтение файлов из этой папки")
    args = parser.parse_args()
    if args.workspace and not args.workspace.is_dir():
        parser.error("Рабочая папка не найдена")
    if not DIST.is_dir():
        parser.error("Сначала выполните npm --prefix web run build")
    uvicorn.run(
        create_app(args.workspace.resolve() if args.workspace else None),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
