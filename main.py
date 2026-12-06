
import subprocess
import sys
import re
import time
import socket
import shutil
import atexit
import signal
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = BASE_DIR / "public_url.txt"

HOST = "127.0.0.1"
PORT = 8000
LOCAL_URL = f"http://{HOST}:{PORT}"

URL_PATTERN = re.compile(
    r"https://[a-zA-Z0-9-]+\.loca\.lt"
)

uvicorn = None
localtunnel = None
is_stopping = False


def wait_for_server(process, timeout=60):
    """Chờ FastAPI khởi động."""

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        if process.poll() is not None:
            return False

        try:
            with socket.create_connection(
                (HOST, PORT), timeout=1
            ):
                return True

        except OSError:
            time.sleep(0.5)

    return False


def is_port_in_use():
    """Kiểm tra port đang được sử dụng."""

    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex((HOST, PORT)) == 0


def stop_process(process):
    """Dừng tiến trình và toàn bộ tiến trình con."""

    if process is None:
        return

    if process.poll() is not None:
        return

    try:
        if sys.platform == "win32":
            subprocess.run(
                [
                    "taskkill",
                    "/PID", str(process.pid),
                    "/T",
                    "/F"
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10
            )
        else:
            process.terminate()

        process.wait(timeout=5)

    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)


def cleanup():
    """Dọn dẹp toàn bộ tài nguyên khi thoát."""

    global is_stopping

    if is_stopping:
        return

    is_stopping = True

    print("\n[INFO] Stopping servers...", flush=True)

    # Dừng tunnel trước
    stop_process(localtunnel)

    # Dừng FastAPI sau
    stop_process(uvicorn)

    # Xóa URL hết hiệu lực
    OUTPUT_FILE.write_text("", encoding="utf-8")

    # Chờ hệ điều hành giải phóng port
    if uvicorn is not None:
        for _ in range(20):
            if not is_port_in_use():
                break

            time.sleep(0.25)

        if is_port_in_use():
            print(f"[WARNING] Port {PORT} is still in use.")
        else:
            print(f"[SUCCESS] Port {PORT} released.")

    print("[INFO] Servers stopped.", flush=True)


def signal_handler(signum, frame):
    """Chuyển tín hiệu dừng thành SystemExit."""

    raise SystemExit(0)


def main():

    global uvicorn, localtunnel

    public_url = None

    try:
        # Kiểm tra port trước khi khởi chạy
        if is_port_in_use():
            print(f"[ERROR] Port {PORT} is already in use.")
            return

        OUTPUT_FILE.write_text("", encoding="utf-8")

        # Khởi chạy FastAPI
        print("[INFO] Starting FastAPI...")

        uvicorn = subprocess.Popen(
            [
                sys.executable,
                "-m", "uvicorn",
                "app:app",
                "--host", HOST,
                "--port", str(PORT),
                "--no-access-log"
            ],
            cwd=BASE_DIR
        )

        if not wait_for_server(uvicorn):
            print("[ERROR] FastAPI startup failed.")
            return

        print(f"[SUCCESS] Local URL: {LOCAL_URL}")

        # Tìm LocalTunnel
        lt_command = shutil.which(
            "lt.cmd" if sys.platform == "win32" else "lt"
        )

        # Tìm trong thư mục npm mặc định nếu PATH chưa cập nhật
        if not lt_command and sys.platform == "win32":
            fallback = Path.home() / "AppData" / "Roaming" / "npm" / "lt.cmd"

            if fallback.is_file():
                lt_command = str(fallback)

        if not lt_command:
            print("[ERROR] LocalTunnel not found.")
            print(f"[INFO] Local URL: {LOCAL_URL}")
            uvicorn.wait()
            return

        # Khởi chạy LocalTunnel
        print("[INFO] Starting LocalTunnel...")

        localtunnel = subprocess.Popen(
            [
                lt_command,
                "--port", str(PORT)
            ],
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )

        # Đọc log LocalTunnel
        for line in localtunnel.stdout:

            match = URL_PATTERN.search(line)

            if match and public_url is None:

                public_url = match.group(0)

                OUTPUT_FILE.write_text(
                    public_url + "\n",
                    encoding="utf-8"
                )

                print("\n" + "=" * 65)
                print("              SERVER IS READY")
                print("=" * 65)
                print(f"Local URL  : {LOCAL_URL}")
                print(f"Saved to   : {OUTPUT_FILE}")
                print("-" * 65)
                print(f"PUBLIC URL : {public_url}")
                print("=" * 65, flush=True)

            else:
                print(line, end="", flush=True)

        localtunnel.wait()

        OUTPUT_FILE.write_text("", encoding="utf-8")

        print("\n[WARNING] LocalTunnel stopped.")
        print(f"[INFO] FastAPI remains available: {LOCAL_URL}")

        uvicorn.wait()

    except KeyboardInterrupt:
        pass

    except Exception as error:
        print(f"[ERROR] {error}")

    finally:
        cleanup()


if __name__ == "__main__":

    # Đăng ký dọn dẹp khi Python thoát
    atexit.register(cleanup)

    # Xử lý tín hiệu dừng chương trình
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal_handler)

    main()
