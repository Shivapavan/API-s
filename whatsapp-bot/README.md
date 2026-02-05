# WhatsApp Auto-Reply Bot

A Python-based WhatsApp automation bot that automatically replies to incoming messages using keyword matching. Built with **Flask** and the **Twilio WhatsApp API**.

## Features

- **Keyword-based auto-replies** - Matches incoming messages against configurable rules
- **Dynamic responses** - Jokes, quotes, and real-time server time
- **REST API** for managing rules and sending proactive messages
- **Add custom rules at runtime** via API endpoint
- **Webhook-based architecture** - Works with Twilio WhatsApp Sandbox or Business API

## Project Structure

```
whatsapp-bot/
├── app.py              # Flask server with webhook endpoints
├── reply_engine.py     # Keyword matching and reply generation engine
├── config.py           # Configuration loader (reads from .env)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .gitignore
```

## Prerequisites

- Python 3.8+
- A [Twilio account](https://www.twilio.com/try-twilio) (free tier works)
- [ngrok](https://ngrok.com/) (for local development)

## Setup

### 1. Install Dependencies

```bash
cd whatsapp-bot
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your Twilio credentials:

```
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=your_auth_token_here
TWILIO_WHATSAPP_NUMBER=whatsapp:+14155238886
```

### 3. Activate Twilio WhatsApp Sandbox

1. Go to [Twilio Console > Messaging > WhatsApp Sandbox](https://console.twilio.com/us1/develop/sms/try-it-out/whatsapp-learn)
2. Follow the instructions to join the sandbox (send a WhatsApp message to the Twilio number)
3. Note the sandbox number (default: `+14155238886`)

### 4. Run the Bot

```bash
python app.py
```

The server starts on `http://localhost:5000`.

### 5. Expose with ngrok (for local development)

```bash
ngrok http 5000
```

Copy the HTTPS URL (e.g., `https://abc123.ngrok.io`).

### 6. Configure Twilio Webhook

1. Go to [Twilio WhatsApp Sandbox Settings](https://console.twilio.com/us1/develop/sms/try-it-out/whatsapp-learn)
2. Set **"When a message comes in"** to: `https://abc123.ngrok.io/webhook`
3. Method: **POST**
4. Save

## API Endpoints

| Method | Endpoint    | Description                          |
|--------|-------------|--------------------------------------|
| GET    | `/`         | Health check                         |
| POST   | `/webhook`  | Twilio incoming message webhook      |
| POST   | `/send`     | Send a proactive WhatsApp message    |
| GET    | `/rules`    | List all auto-reply rules            |
| POST   | `/add-rule` | Add a new auto-reply rule at runtime |

### Send a Proactive Message

```bash
curl -X POST http://localhost:5000/send \
  -H "Content-Type: application/json" \
  -d '{"to": "whatsapp:+1234567890", "message": "Hello from the bot!"}'
```

### Add a Custom Rule

```bash
curl -X POST http://localhost:5000/add-rule \
  -H "Content-Type: application/json" \
  -d '{"keywords": ["pricing", "price", "cost"], "response": "Our plans start at $9.99/month. Visit example.com/pricing for details.", "category": "sales"}'
```

### List All Rules

```bash
curl http://localhost:5000/rules
```

## Built-in Commands

| Command     | Description                  |
|-------------|------------------------------|
| `hi/hello`  | Greeting message             |
| `menu`      | Show available commands      |
| `hours`     | Business hours               |
| `contact`   | Contact information          |
| `status`    | Service status check         |
| `time`      | Current server time          |
| `about`     | About the bot                |
| `joke`      | Random programming joke      |
| `quote`     | Random motivational quote    |

## Deployment (Production)

For production, use **gunicorn**:

```bash
gunicorn app:app --bind 0.0.0.0:5000 --workers 4
```

Deploy to any platform that supports Python web apps (Heroku, Railway, Render, AWS, etc.).

## How It Works

```
User sends WhatsApp message
        |
        v
Twilio receives message
        |
        v
Twilio POSTs to /webhook
        |
        v
Flask extracts message text
        |
        v
ReplyEngine matches keywords
        |
        v
Bot sends reply via TwiML
        |
        v
User receives auto-reply
```
