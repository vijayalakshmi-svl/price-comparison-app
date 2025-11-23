import os
from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, send_from_directory, abort
)
from werkzeug.utils import secure_filename
from PIL import Image

# ------------------- CONFIG -------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
SECRET_KEY = os.environ.get("SECRET_KEY") or "dev-secret-change-in-production-2025"
DEBUG = True  # Set to False in production

# Create upload folder
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config.update(
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    SECRET_KEY=SECRET_KEY,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax'
)

# ------------------- MODEL LOADING (HuggingFace ViT) -------------------
try:
    from transformers import pipeline
    clf = pipeline("image-classification", model="google/vit-base-patch16-224")
    print("HuggingFace ViT image-classification model loaded successfully!")
except Exception as e:
    clf = None
    print("Warning: Running in demo mode (no AI) —", e)

# ------------------- In-Memory Storage (Demo) -------------------
users = {}                    # {username: {password, full_name, details}}
recent_searches = []          # Global recent (last 10)
user_searches = {}            # Per-user recent searches: {username: [list]}

# ------------------- CANONICAL LABEL MAPPING -------------------
# Map raw model labels to our internal product categories
CANONICAL_MAP = {
    # Phones
    "cellular telephone": "smartphone",
    "mobile phone": "smartphone",
    "smartphone": "smartphone",
    "iphone": "smartphone",

    # Fridge
    "refrigerator": "refrigerator",
    "icebox": "refrigerator",

    # Washing machine
    "washing machine": "washing machine",
    "washer": "washing machine",

    # Tablet
    "tablet computer": "tablet",
    "ipad": "tablet",
    "laptop": "laptop",        # you can still support laptops too
}

def canonicalize(name: str) -> str:
    key = name.strip().lower()
    return CANONICAL_MAP.get(key, key)

# ------------------- Price Catalog (Exact Lists) -------------------
# Keys are our canonical names from above
PRICE_CATALOG = {
    "refrigerator": [
        {
            "store": "Amazon",
            "title": "Godrej 260L 2 Star Frost-Free Double Door Refrigerator",
            "price": "₹26,990",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": "Godrej 260L 2 Star Frost-Free Double Door Refrigerator",
            "price": "₹25,999",
            "shipping": "₹99",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Reliance Digital",
            "title": "Godrej 260L 2 Star Double Door Refrigerator",
            "price": "₹27,490",
            "shipping": "Free",
            "url": "https://www.reliancedigital.in"
        },
    ],
    "washing machine": [
        {
            "store": "Amazon",
            "title": "LG 8kg Front Load Washing Machine (Inverter Direct Drive)",
            "price": "₹38,990",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": "LG 8kg Front Load Washing Machine (Inverter DD)",
            "price": "₹37,499",
            "shipping": "₹99",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Croma",
            "title": "LG 8kg Steam Front Load Washing Machine",
            "price": "₹39,990",
            "shipping": "Free",
            "url": "https://www.croma.com"
        },
    ],
    "smartphone": [
        {
            "store": "Amazon",
            "title": "128GB 5G Smartphone (6.1\" AMOLED, Dual Camera)",
            "price": "₹54,999",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": "128GB 5G Smartphone (6.1\" Display)",
            "price": "₹53,499",
            "shipping": "₹49",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Vijay Sales",
            "title": "128GB 5G Smartphone",
            "price": "₹55,990",
            "shipping": "Free",
            "url": "https://www.vijaysales.com"
        },
    ],
    "tablet": [
        {
            "store": "Amazon",
            "title": "Samsung Galaxy Tab S6 Lite Wi-Fi + S Pen",
            "price": "₹30,999",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": "Samsung Galaxy Tab S6 Lite Wi-Fi",
            "price": "₹29,999",
            "shipping": "₹79",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Samsung Store",
            "title": "Samsung Galaxy Tab S6 Lite (Official Store)",
            "price": "₹31,499",
            "shipping": "Free",
            "url": "https://www.samsung.com"
        },
    ],
    # optional: keep old generic ones
    "laptop": [
        {
            "store": "Amazon",
            "title": "14\" Laptop, 8GB RAM, 512GB SSD",
            "price": "₹42,999",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": "14\" Laptop, 8GB RAM, 512GB SSD",
            "price": "₹41,499",
            "shipping": "₹99",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Croma",
            "title": "14\" Laptop, 8GB RAM, 512GB SSD",
            "price": "₹43,199",
            "shipping": "Free",
            "url": "https://www.croma.com"
        },
    ],
}

def get_price_comparison(product_name: str):
    """
    Return price comparison for known products.
    If label not in catalog, use a generic fallback.
    """
    # product_name is already canonical from predict_product()
    key = canonicalize(product_name)

    if key in PRICE_CATALOG:
        return PRICE_CATALOG[key]

    # Fallback generic comparison
    return [
        {
            "store": "Amazon",
            "title": f"{product_name} (Generic)",
            "price": "₹1,999",
            "shipping": "Free",
            "url": "https://www.amazon.in"
        },
        {
            "store": "Flipkart",
            "title": f"{product_name} (Generic)",
            "price": "₹1,949",
            "shipping": "₹40",
            "url": "https://www.flipkart.com"
        },
        {
            "store": "Myntra",
            "title": f"{product_name} (Generic)",
            "price": "₹2,049",
            "shipping": "Free",
            "url": "https://www.myntra.com"
        },
    ]

# ------------------- Helpers -------------------
def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_product(image_path: str):
    """
    Use ViT to detect product.
    Returns: (canonical_name_for_pricing, full_prediction_list)
    """
    if clf is None:
        name = os.path.splitext(os.path.basename(image_path))[0].replace("_", " ").title()
        return name, [{"label": name, "score": 0.0}]

    try:
        results = clf(image_path, top_k=3)
        print("DEBUG - raw model results:", results)

        raw_label = results[0]["label"].replace("_", " ")
        canonical = canonicalize(raw_label)

        formatted = [
            {
                "label": r["label"].replace("_", " "),
                "score": float(r["score"])
            }
            for r in results
        ]
        # We return canonical (like "refrigerator") so price lookup matches
        return canonical, formatted

    except Exception as e:
        print("Prediction error:", e)
        fallback = os.path.splitext(os.path.basename(image_path))[0].replace("_", " ").title()
        return fallback, [{"label": fallback, "score": 0.0}]


def get_user_recent(username: str):
    return user_searches.get(username, [])[-10:]


def add_recent_search(username: str, product: str):
    if username not in user_searches:
        user_searches[username] = []
    user_searches[username].insert(0, product)
    user_searches[username] = user_searches[username][:10]

# ------------------- Routes -------------------
@app.route("/")
def index():
    return redirect(url_for("home"))


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please enter both username and password.", "danger")
            return redirect(url_for("login"))

        user = users.get(username)
        if user and user["password"] == password:
            session["user"] = username
            flash(f"Welcome back, {user.get('full_name', username)}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template("login.html")


@app.route("/create-account", methods=["GET", "POST"])
def create_account():
    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        full_name = request.form.get("fullname", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not all([username, full_name, password]):
            flash("Username, full name, and password are required.", "warning")
        elif password != confirm:
            flash("Passwords do not match.", "warning")
        elif username in users:
            flash("Username already taken. Try another.", "warning")
        else:
            users[username] = {
                "password": password,
                "full_name": full_name,
                "details": {
                    k: request.form.get(k, "")
                    for k in ["age", "dob", "city", "state", "pincode", "location", "gender"]
                }
            }
            flash("Account created! Please log in.", "success")
            return redirect(url_for("login"))

    return render_template("create_account.html")


@app.route("/compare", methods=["GET", "POST"])
def compare():
    prediction = None
    image_path = None
    products = []

    if request.method == "POST" and "file" in request.files:
        file = request.files["file"]
        if not file or file.filename == "":
            flash("No file selected.", "warning")
        elif not allowed_file(file.filename):
            flash("Invalid file type. Use images only (jpg, png, etc.)", "warning")
        else:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            image_path = url_for("uploaded_file", filename=filename)
            product_name, prediction = predict_product(filepath)

            # ✅ Use our exact catalog for price comparison
            products = get_price_comparison(product_name)

            # Save to recent (global + user if logged in)
            recent_searches.insert(0, product_name)
            recent_searches[:] = recent_searches[:10]
            if session.get("user"):
                add_recent_search(session["user"], product_name)

    return render_template(
        "compare.html",
        prediction=prediction,
        image_path=image_path,
        products=products,
        recent_searches=recent_searches[:5]
    )


@app.route("/dashboard")
def dashboard():
    if not session.get("user"):
        flash("Please log in to access dashboard.", "info")
        return redirect(url_for("login"))

    username = session["user"]
    recent = get_user_recent(username)

    return render_template(
        "dashboard.html",
        username=username,
        recent_searches=recent,
        uploaded_image=None,
        product_name=None
    )


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    try:
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)
    except FileNotFoundError:
        abort(404)


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404


# ------------------- Run App -------------------
if __name__ == "__main__":
    print(f"\nCompario is running at http://127.0.0.1:5000")
    print(f"Upload folder: {UPLOAD_FOLDER}")
    print(f"AI Model loaded: {'Yes' if clf else 'No (Demo Mode)'}")
    app.run(host="0.0.0.0", port=5000, debug=DEBUG)
