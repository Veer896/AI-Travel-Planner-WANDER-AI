"""
AI Smart Travel Planner - Flask Backend
Uses Mistral AI's API (free tier) for intelligent travel planning
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from functools import wraps
from dotenv import load_dotenv
import requests
import json
import hashlib
import os

load_dotenv()  # reads variables from a .env file in this same folder

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "travel-planner-secret-2024")

# ─── Simple in-memory user store (replace with DB in production) ───────────────
USERS = {}  # { email: { name, password_hash } }

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ─── Auth Routes ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        if not name or not email or not password:
            return render_template("signup.html", error="All fields are required.")
        if password != confirm:
            return render_template("signup.html", error="Passwords do not match.")
        if len(password) < 6:
            return render_template("signup.html", error="Password must be at least 6 characters.")
        if email in USERS:
            return render_template("signup.html", error="Email already registered.")

        USERS[email] = {"name": name, "password_hash": hash_password(password)}
        session["user"] = {"email": email, "name": name}
        return redirect(url_for("dashboard"))

    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = USERS.get(email)
        if not user or user["password_hash"] != hash_password(password):
            return render_template("login.html", error="Invalid email or password.")

        session["user"] = {"email": email, "name": user["name"]}
        return redirect(url_for("dashboard"))

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ─── App Routes ────────────────────────────────────────────────────────────────

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session["user"])

# ─── AI API Endpoint ───────────────────────────────────────────────────────────

# Mistral's chat completions endpoint (OpenAI-compatible schema)
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"

# Free-tier-friendly models on Mistral's "La Plateforme":
#   - "mistral-small-latest"   -> small, fast, generally available on the free tier
#   - "open-mistral-nemo"      -> open-weight model, also free-tier friendly
# Pick whichever your free API key has access to. Check your usage limits at
# https://console.mistral.ai/
MISTRAL_MODEL = os.environ.get("MISTRAL_MODEL", "mistral-small-latest")


@app.route("/api/plan", methods=["POST"])
@login_required
def plan_trip():
    data        = request.get_json()
    destination = data.get("destination", "")
    days        = data.get("days", 5)
    budget      = data.get("budget", "moderate")
    interests   = data.get("interests", [])
    start_date  = data.get("start_date", "")

    if not destination:
        return jsonify({"error": "Destination is required"}), 400

    interests_str = ", ".join(interests) if interests else "general sightseeing"

    prompt = f"""You are an expert travel planner. Create a detailed {days}-day travel itinerary for {destination}.

Trip details:
- Duration: {days} days
- Budget level: {budget} (budget/moderate/luxury)
- Interests: {interests_str}
- Travel dates: {start_date if start_date else "flexible"}

Please provide a comprehensive travel plan in the following JSON format:
{{
  "destination": "{destination}",
  "summary": "2-3 sentence overview of the trip",
  "best_time": "best time to visit this destination",
  "budget_estimate": "estimated total cost range in USD",
  "highlights": ["top highlight 1", "top highlight 2", "top highlight 3"],
  "itinerary": [
    {{
      "day": 1,
      "title": "Day title",
      "morning": "Morning activity description",
      "afternoon": "Afternoon activity description",
      "evening": "Evening activity description",
      "accommodation": "Recommended accommodation type",
      "meals": "Recommended local dishes or restaurants"
    }}
  ],
  "travel_tips": ["tip 1", "tip 2", "tip 3", "tip 4"],
  "packing_essentials": ["item 1", "item 2", "item 3", "item 4", "item 5"],
  "local_phrases": [
    {{"phrase": "Hello", "translation": "local language equivalent"}},
    {{"phrase": "Thank you", "translation": "local language equivalent"}}
  ]
}}

Respond ONLY with the JSON object, no extra text."""

    try:
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            # Return mock data if no API key set
            return jsonify(get_mock_plan(destination, days, budget, interests_str))

        response = requests.post(
            MISTRAL_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": MISTRAL_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 4096,
                # Ask Mistral to force valid JSON output where supported
                "response_format": {"type": "json_object"},
            },
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()
        response_text = result["choices"][0]["message"]["content"].strip()

        # Strip markdown fences if present (in case response_format isn't honored)
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]

        plan = json.loads(response_text)
        return jsonify(plan)

    except requests.exceptions.HTTPError as e:
        # Surface Mistral's error message (e.g. bad key, rate limit, invalid model)
        try:
            detail = response.json()
        except Exception:
            detail = response.text
        return jsonify({"error": f"Mistral API error: {detail}"}), response.status_code
    except json.JSONDecodeError:
        return jsonify({"error": "Failed to parse AI response. Please try again."}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def get_mock_plan(destination, days, budget, interests):
    """Returns a demo plan when no API key is configured."""
    return {
        "destination": destination,
        "summary": f"An incredible {days}-day journey through {destination} awaits you. Experience the perfect blend of culture, cuisine, and adventure tailored to your {budget} budget.",
        "best_time": "October to April (dry season) for the best weather",
        "budget_estimate": f"${days * 150}–${days * 300} per person depending on choices",
        "highlights": [
            f"Iconic landmarks of {destination}",
            "Local street food & culinary experiences",
            "Hidden gems off the tourist trail"
        ],
        "itinerary": [
            {
                "day": i + 1,
                "title": f"Day {i+1}: Explore {destination}",
                "morning": f"Start Day {i+1} with a visit to the local market and a traditional breakfast at a nearby café.",
                "afternoon": f"Afternoon guided tour of key cultural sites and museums. Time for shopping and exploration.",
                "evening": f"Sunset views from a rooftop restaurant, followed by an evening walk through the old quarter.",
                "accommodation": f"{'Boutique hotel' if budget == 'luxury' else 'Comfortable guesthouse'} in the city center",
                "meals": "Try local specialties — ask your host for hidden gem restaurants!"
            }
            for i in range(int(days))
        ],
        "travel_tips": [
            "Always carry some local currency for small vendors",
            "Download offline maps before you arrive",
            "Book popular attractions in advance to skip queues",
            "Travel insurance is strongly recommended"
        ],
        "packing_essentials": [
            "Lightweight, breathable clothing",
            "Comfortable walking shoes",
            "Universal power adapter",
            "Sunscreen and insect repellent",
            "Reusable water bottle"
        ],
        "local_phrases": [
            {"phrase": "Hello", "translation": "Namaste / Bonjour / Hola"},
            {"phrase": "Thank you", "translation": "Shukriya / Merci / Gracias"}
        ]
    }


if __name__ == "__main__":
    print("=" * 50)
    print("  AI Smart Travel Planner")
    print("  Running at http://127.0.0.1:5000")
    print("=" * 50)
    print("\nSet MISTRAL_API_KEY env variable to enable real AI.")
    print("Demo mode active (mock data) if no API key set.\n")
    app.run(debug=True)
