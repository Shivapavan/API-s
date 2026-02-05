"""
WhatsApp Auto-Reply Bot
========================
A Flask-based webhook server that receives incoming WhatsApp messages
via Twilio and sends automated replies using the ReplyEngine.

Usage:
    python app.py

Setup:
    1. Create a Twilio account and activate the WhatsApp Sandbox
    2. Copy .env.example to .env and fill in your credentials
    3. Run this server and expose it via ngrok or deploy to a cloud platform
    4. Set the Twilio webhook URL to: https://<your-domain>/webhook
"""

import logging
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from twilio.rest import Client

from config import (
    TWILIO_ACCOUNT_SID,
    TWILIO_AUTH_TOKEN,
    TWILIO_WHATSAPP_NUMBER,
    BOT_NAME,
    DEBUG,
    PORT,
)
from reply_engine import ReplyEngine

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(BOT_NAME)

# Initialize Flask app
app = Flask(__name__)

# Initialize the reply engine
reply_engine = ReplyEngine()

# Initialize Twilio client (for sending proactive messages)
twilio_client = None
if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN:
    twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    logger.info("Twilio client initialized successfully.")
else:
    logger.warning(
        "Twilio credentials not set. Bot will run in webhook-only mode. "
        "Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN in your .env file."
    )


@app.route("/", methods=["GET"])
def index():
    """Health check endpoint."""
    return {
        "status": "running",
        "bot": BOT_NAME,
        "message": "WhatsApp Auto-Reply Bot is active. POST to /webhook for messages.",
    }


@app.route("/webhook", methods=["POST"])
def webhook():
    """
    Twilio WhatsApp Webhook endpoint.

    Receives incoming WhatsApp messages from Twilio and responds
    with automated replies based on the ReplyEngine rules.

    Twilio sends POST data with:
        - Body: The message text
        - From: Sender's WhatsApp number (whatsapp:+1234567890)
        - To: Bot's WhatsApp number
        - MessageSid: Unique message identifier
    """
    # Extract message details from Twilio's POST request
    incoming_message = request.form.get("Body", "").strip()
    sender = request.form.get("From", "unknown")
    message_sid = request.form.get("MessageSid", "N/A")

    logger.info(
        "Incoming message | From: %s | SID: %s | Body: %s",
        sender,
        message_sid,
        incoming_message,
    )

    # Get automated reply from the engine
    reply_text = reply_engine.get_reply(incoming_message)

    logger.info("Auto-reply | To: %s | Reply: %s", sender, reply_text[:100])

    # Build TwiML response
    response = MessagingResponse()
    response.message(reply_text)

    return str(response), 200, {"Content-Type": "application/xml"}


@app.route("/send", methods=["POST"])
def send_message():
    """
    Proactive message sending endpoint.

    Send a WhatsApp message to a specific number.

    JSON body:
        {
            "to": "whatsapp:+1234567890",
            "message": "Hello from the bot!"
        }
    """
    if not twilio_client:
        return {"error": "Twilio client not configured. Check your .env credentials."}, 500

    data = request.get_json()
    if not data or "to" not in data or "message" not in data:
        return {"error": "Request must include 'to' and 'message' fields."}, 400

    to_number = data["to"]
    message_body = data["message"]

    # Ensure WhatsApp format
    if not to_number.startswith("whatsapp:"):
        to_number = f"whatsapp:{to_number}"

    try:
        message = twilio_client.messages.create(
            body=message_body,
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to_number,
        )
        logger.info("Message sent | To: %s | SID: %s", to_number, message.sid)
        return {"status": "sent", "message_sid": message.sid}
    except Exception as e:
        logger.error("Failed to send message: %s", str(e))
        return {"error": str(e)}, 500


@app.route("/rules", methods=["GET"])
def list_rules():
    """List all auto-reply rules configured in the engine."""
    rules_list = []
    for rule in reply_engine.rules:
        rules_list.append({
            "keywords": rule["keywords"],
            "category": rule["category"],
            "is_dynamic": rule["is_dynamic"],
            "response_preview": (
                "[dynamic]" if rule["is_dynamic"]
                else rule["response"][:80] + "..."
                if len(rule["response"]) > 80
                else rule["response"]
            ),
        })
    return {"total_rules": len(rules_list), "rules": rules_list}


@app.route("/add-rule", methods=["POST"])
def add_rule():
    """
    Add a new auto-reply rule at runtime.

    JSON body:
        {
            "keywords": ["keyword1", "keyword2"],
            "response": "The reply text",
            "category": "custom"
        }
    """
    data = request.get_json()
    if not data or "keywords" not in data or "response" not in data:
        return {"error": "Request must include 'keywords' (list) and 'response' (string)."}, 400

    keywords = data["keywords"]
    response = data["response"]
    category = data.get("category", "custom")

    if not isinstance(keywords, list) or not keywords:
        return {"error": "'keywords' must be a non-empty list of strings."}, 400

    reply_engine.add_rule(keywords=keywords, response=response, category=category)
    logger.info("New rule added | Keywords: %s | Category: %s", keywords, category)

    return {
        "status": "added",
        "keywords": keywords,
        "category": category,
        "total_rules": len(reply_engine.rules),
    }


if __name__ == "__main__":
    logger.info("Starting %s on port %d (debug=%s)", BOT_NAME, PORT, DEBUG)
    logger.info("Webhook URL: http://localhost:%d/webhook", PORT)
    logger.info("Configure this URL in your Twilio WhatsApp Sandbox settings.")
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)
