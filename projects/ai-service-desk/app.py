"""启动企服台 IT 服务台智能助手。"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import webbrowser

from service_desk.web import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="企服台 · 企业 IT 服务台智能助手（本地演示）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机可访问")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")), help="端口，默认 7860")
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = parser.parse_args()
    app = create_app()
    url = f"http://{args.host}:{args.port}"
    print("=" * 64)
    print("  企服台 · 企业 IT 服务台智能助手")
    print(f"  本地地址：{url}")
    print(f"  运行模式：{app.config['AGENT'].public_config()['mode_label']}")
    print("  按 Ctrl+C 停止服务；所有演示数据都保存在本项目 data 目录。")
    print("=" * 64, flush=True)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n服务已停止。")
        sys.exit(0)
