from app import app
import webview
from threading import Thread

def run_flask():
    app.run(port=5000, debug=False)

if __name__ == "__main__":
    # Start flask server in background
    thread = Thread(target=run_flask)
    thread.daemon = True
    thread.start()

    # Open desktop window
    webview.create_window("SDG Nexus", "http://127.0.0.1:5000")
    webview.start()