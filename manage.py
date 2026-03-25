import sys
import os

VENV_PYTHON = r".\.venv\Scripts\python.exe"

def run_game():
    print("🚀 Running Flappy Bird...")
    os.system(f'"{VENV_PYTHON}" flappy_game.py')

def install_packages():
    print("📦 Installing dependencies...")
    os.system(f'"{VENV_PYTHON}" -m pip install gymnasium pygame flappy-bird-gymnasium torch')

def show_help():
    print("""
Usage:
    python manage.py run       → Run the game
    python manage.py install   → Install dependencies
""")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        show_help()
    else:
        command = sys.argv[1]

        if command == "run":
            run_game()
        elif command == "install":
            install_packages()
        else:
            print("❌ Unknown command")
            show_help()
            
