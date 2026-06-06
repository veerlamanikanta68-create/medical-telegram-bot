import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai


load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

app = Flask(__name__)


@dataclass
class BotState:
    running: bool = False
    last_error: str = ""
    last_message: str = ""
    started_at: Optional[float] = None


state = BotState()
state_lock = threading.RLock()
stop_event = threading.Event()
bot_thread: Optional[threading.Thread] = None


def telegram_api(method: str, **payload):
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_TOKEN is missing. Add it to your .env file.")

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/{method}"
    response = requests.post(url, json=payload, timeout=35)
    response.raise_for_status()
    data = response.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("description", "Telegram API request failed"))
    return data


def ask_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text or "I could not generate a response."


def send_message(chat_id: int, text: str):
    telegram_api(
        "sendMessage",
        chat_id=chat_id,
        text=text[:4096],
    )


def handle_update(update: dict):
    message = update.get("message") or update.get("edited_message")
    if not message:
        return

    chat = message.get("chat", {})
    chat_id = chat.get("id")
    text = message.get("text", "")
    if not chat_id or not text:
        return

    if text.startswith("/start"):
        send_message(chat_id, "Hello. Send me a message and I will answer using Gemini.")
        return

    if text.startswith("/help"):
        send_message(chat_id, "Ask any question in this chat. Use the web page to start or stop the bot.")
        return

    with state_lock:
        state.last_message = text

    try:
        answer = ask_gemini(text)
    except Exception as exc:
        answer = f"Gemini error: {exc}"
        with state_lock:
            state.last_error = str(exc)

    send_message(chat_id, answer)


def polling_loop():
    offset = None
    try:
        telegram_api("deleteWebhook", drop_pending_updates=True)
    except Exception as exc:
        with state_lock:
            state.last_error = str(exc)

    while not stop_event.is_set():
        try:
            payload = {"timeout": 25, "allowed_updates": ["message", "edited_message"]}
            if offset is not None:
                payload["offset"] = offset

            data = telegram_api("getUpdates", **payload)
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                handle_update(update)

            with state_lock:
                state.last_error = ""
        except requests.RequestException as exc:
            with state_lock:
                state.last_error = f"Network error: {exc}"
            time.sleep(3)
        except Exception as exc:
            with state_lock:
                state.last_error = str(exc)
            time.sleep(3)

    with state_lock:
        state.running = False


def public_state():
    with state_lock:
        uptime = None
        if state.running and state.started_at:
            uptime = int(time.time() - state.started_at)

        return {
            "running": state.running,
            "last_error": state.last_error,
            "last_message": state.last_message,
            "uptime": uptime,
            "model": GEMINI_MODEL,
            "configured": bool(TELEGRAM_TOKEN and GEMINI_API_KEY),
        }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(public_state())


@app.post("/api/start")
def start_bot():
    global bot_thread

    if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
        return jsonify({"ok": False, "error": "Add TELEGRAM_TOKEN and GEMINI_API_KEY to .env first."}), 400

    with state_lock:
        if state.running:
            return jsonify({"ok": True, "state": public_state()})
        state.running = True
        state.last_error = ""
        state.started_at = time.time()

    stop_event.clear()
    bot_thread = threading.Thread(target=polling_loop, name="telegram-bot", daemon=True)
    bot_thread.start()
    return jsonify({"ok": True, "state": public_state()})


@app.post("/api/stop")
def stop_bot():
    stop_event.set()
    with state_lock:
        state.running = False
    return jsonify({"ok": True, "state": public_state()})


@app.post("/api/test")
def test_gemini():
    prompt = request.json.get("prompt", "Explain how AI works in a few words") if request.is_json else "Explain how AI works in a few words"
    try:
        return jsonify({"ok": True, "text": ask_gemini(prompt)})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
        threaded=True,
    )
