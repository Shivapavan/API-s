"""
WhatsApp Auto-Reply Engine
===========================
Keyword-based reply engine that matches incoming messages
to predefined responses. Supports exact matches, keyword matching,
and regex patterns.
"""

import re
from datetime import datetime


class ReplyEngine:
    """Handles message matching and auto-reply generation."""

    def __init__(self):
        self.rules = []
        self._load_default_rules()

    def _load_default_rules(self):
        """Load built-in auto-reply rules."""

        # Greeting replies
        self.add_rule(
            keywords=["hi", "hello", "hey", "hola", "sup", "yo"],
            response="Hello! Welcome to AutoReplyBot. How can I help you today?\n\nType *menu* to see available commands.",
            category="greeting",
        )

        # Menu / Help
        self.add_rule(
            keywords=["menu", "help", "options", "commands"],
            response=(
                "*Available Commands:*\n\n"
                "1. *menu* - Show this menu\n"
                "2. *hours* - Business hours\n"
                "3. *contact* - Contact information\n"
                "4. *status* - Check service status\n"
                "5. *time* - Current server time\n"
                "6. *about* - About this bot\n"
                "7. *joke* - Get a random joke\n"
                "8. *quote* - Get a motivational quote\n\n"
                "Or just type your question and we'll try to help!"
            ),
            category="help",
        )

        # Business hours
        self.add_rule(
            keywords=["hours", "timing", "schedule", "open", "close"],
            response=(
                "*Business Hours:*\n\n"
                "Monday - Friday: 9:00 AM - 6:00 PM\n"
                "Saturday: 10:00 AM - 4:00 PM\n"
                "Sunday: Closed\n\n"
                "We typically respond within 30 minutes during business hours."
            ),
            category="info",
        )

        # Contact info
        self.add_rule(
            keywords=["contact", "email", "phone", "address", "reach"],
            response=(
                "*Contact Information:*\n\n"
                "Email: support@example.com\n"
                "Phone: +1-234-567-8900\n"
                "Website: www.example.com\n\n"
                "Feel free to reach out through any channel!"
            ),
            category="info",
        )

        # Status check
        self.add_rule(
            keywords=["status", "service", "working"],
            response="All systems are *operational*. No issues detected.",
            category="status",
        )

        # About
        self.add_rule(
            keywords=["about", "who", "what"],
            response=(
                "*About AutoReplyBot:*\n\n"
                "I'm an automated WhatsApp reply bot built with Python and Twilio.\n"
                "I can answer common questions, provide information, and route "
                "complex queries to a human agent.\n\n"
                "Version: 1.0.0"
            ),
            category="info",
        )

        # Goodbye
        self.add_rule(
            keywords=["bye", "goodbye", "thanks", "thank you", "quit", "exit"],
            response="Thank you for reaching out! Have a great day. Goodbye!",
            category="farewell",
        )

        # Jokes
        self.add_rule(
            keywords=["joke", "funny", "laugh"],
            response=self._get_joke,
            category="fun",
            is_dynamic=True,
        )

        # Quotes
        self.add_rule(
            keywords=["quote", "motivate", "inspire", "motivation"],
            response=self._get_quote,
            category="fun",
            is_dynamic=True,
        )

        # Time
        self.add_rule(
            keywords=["time", "date", "today"],
            response=self._get_time,
            category="utility",
            is_dynamic=True,
        )

    def add_rule(self, keywords, response, category="general", is_dynamic=False):
        """
        Add a reply rule.

        Args:
            keywords: List of trigger keywords (case-insensitive)
            response: Reply string or callable for dynamic responses
            category: Rule category for organization
            is_dynamic: If True, response is a callable
        """
        self.rules.append({
            "keywords": [kw.lower() for kw in keywords],
            "response": response,
            "category": category,
            "is_dynamic": is_dynamic,
        })

    def get_reply(self, message):
        """
        Match an incoming message and return an appropriate reply.

        Args:
            message: The incoming WhatsApp message text

        Returns:
            str: The reply message
        """
        if not message or not message.strip():
            return "I received an empty message. Type *menu* to see what I can do!"

        cleaned = message.strip().lower()

        # Check each rule for keyword matches
        for rule in self.rules:
            for keyword in rule["keywords"]:
                # Check for exact word match within the message
                pattern = r'\b' + re.escape(keyword) + r'\b'
                if re.search(pattern, cleaned):
                    if rule["is_dynamic"]:
                        return rule["response"]()
                    return rule["response"]

        # Default fallback response
        return self._default_reply(message)

    def _default_reply(self, original_message):
        """Generate a default reply when no rules match."""
        return (
            f"Thanks for your message! I didn't quite understand: "
            f"_{original_message}_\n\n"
            "Type *menu* to see available commands, or a human agent "
            "will get back to you shortly."
        )

    @staticmethod
    def _get_joke():
        """Return a random joke."""
        import random
        jokes = [
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the developer go broke? Because he used up all his cache!",
            "There are only 10 types of people: those who understand binary and those who don't.",
            "A SQL query walks into a bar, sees two tables, and asks: 'Can I JOIN you?'",
            "Why do Java developers wear glasses? Because they can't C#!",
            "What's a programmer's favorite hangout place? Foo Bar!",
            "Why was the JavaScript developer sad? Because he didn't Node how to Express himself!",
            "How many programmers does it take to change a light bulb? None, that's a hardware problem!",
        ]
        return random.choice(jokes)

    @staticmethod
    def _get_quote():
        """Return a random motivational quote."""
        import random
        quotes = [
            '"The only way to do great work is to love what you do." - Steve Jobs',
            '"Innovation distinguishes between a leader and a follower." - Steve Jobs',
            '"Stay hungry, stay foolish." - Steve Jobs',
            '"Code is like humor. When you have to explain it, it\'s bad." - Cory House',
            '"First, solve the problem. Then, write the code." - John Johnson',
            '"The best error message is the one that never shows up." - Thomas Fuchs',
            '"Talk is cheap. Show me the code." - Linus Torvalds',
            '"Any fool can write code that a computer can understand. Good programmers write code that humans can understand." - Martin Fowler',
        ]
        return random.choice(quotes)

    @staticmethod
    def _get_time():
        """Return the current server time."""
        now = datetime.now()
        return (
            f"*Current Server Time:*\n\n"
            f"Date: {now.strftime('%A, %B %d, %Y')}\n"
            f"Time: {now.strftime('%I:%M:%S %p')}\n"
            f"Timezone: Server Local Time"
        )
