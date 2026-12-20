# ==========================================================
# SMART ENERGY DASHBOARD - DATASET INTEGRATED VERSION
# Production-ready Flask app for public hosting.
# Downloads the public UCI household power consumption dataset automatically.
# ==========================================================


import os, zipfile, sqlite3, warnings, urllib.request
from pathlib import Path
from datetime import datetime, timedelta, date
import pandas as pd
from flask import Flask, request, session, redirect, url_for, render_template_string
from markupsafe import Markup

warnings.filterwarnings("ignore")

# -------------------- 1. LOAD THE REAL DATASET --------------------

# Download the dataset automatically from the official UCI repository.
DATA_DIR = Path(os.environ.get("DATA_DIR", "/tmp/smart_energy_data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = Path(os.environ.get("DATASET_PATH", str(DATA_DIR / "individual_household_power_consumption.zip")))
DATASET_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
if not ZIP_PATH.exists():
    print("Downloading the public dataset from the UCI Machine Learning Repository...")
    urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
ZIP_PATH = str(ZIP_PATH)

def load_dataset(zip_path):
    with zipfile.ZipFile(zip_path, "r") as archive:
        candidates = [n for n in archive.namelist()
                      if n.lower().endswith((".txt", ".csv"))]
        if not candidates:
            raise ValueError("The ZIP file does not contain a CSV/TXT dataset.")
        data_file = candidates[0]

        daily_parts = []
        hourly_parts = []
        total_rows = 0
        valid_rows = 0

        with archive.open(data_file) as raw:
            reader = pd.read_csv(
                raw, sep=";", na_values=["?"], chunksize=200000,
                low_memory=False
            )
            for chunk in reader:
                total_rows += len(chunk)
                chunk.columns = [c.strip() for c in chunk.columns]

                required = [
                    "Date", "Time", "Global_active_power",
                    "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
                ]
                missing_columns = [c for c in required if c not in chunk.columns]
                if missing_columns:
                    raise ValueError("Dataset columns missing: " + ", ".join(missing_columns))

                chunk["datetime"] = pd.to_datetime(
                    chunk["Date"].astype(str) + " " + chunk["Time"].astype(str),
                    format="%d/%m/%Y %H:%M:%S", errors="coerce"
                )

                numeric = [
                    "Global_active_power", "Sub_metering_1",
                    "Sub_metering_2", "Sub_metering_3"
                ]
                for col in numeric:
                    chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

                # Do not invent missing readings. Exclude incomplete minutes.
                chunk = chunk.dropna(subset=["datetime"] + numeric)
                chunk = chunk[chunk["Global_active_power"] >= 0]
                if chunk.empty:
                    continue

                valid_rows += len(chunk)

                # Global_active_power is kW averaged over each one-minute interval.
                chunk["house_kwh"] = chunk["Global_active_power"] / 60.0

                # Sub-metering columns are Wh per minute; convert Wh to kWh.
                chunk["kitchen_kwh"] = chunk["Sub_metering_1"] / 1000.0
                chunk["laundry_kwh"] = chunk["Sub_metering_2"] / 1000.0
                chunk["water_ac_kwh"] = chunk["Sub_metering_3"] / 1000.0

                # Transparent estimated splits: the source does not measure these
                # appliances separately. The 50/50 and 80/20 shares are assumptions.
                chunk["microwave_kwh"] = chunk["kitchen_kwh"] * 0.50
                chunk["other_kitchen_kwh"] = chunk["kitchen_kwh"] * 0.50
                chunk["washing_machine_kwh"] = chunk["laundry_kwh"] * 0.80
                chunk["other_laundry_kwh"] = chunk["laundry_kwh"] * 0.20
                chunk["water_heater_kwh"] = chunk["water_ac_kwh"] * 0.50
                chunk["ac_kwh"] = chunk["water_ac_kwh"] * 0.50

                # Residual is an unallocated household load, NOT a named appliance.
                known = (chunk["kitchen_kwh"] + chunk["laundry_kwh"] +
                         chunk["water_ac_kwh"])
                chunk["other_kwh"] = (chunk["house_kwh"] - known).clip(lower=0)

                chunk["day"] = chunk["datetime"].dt.strftime("%Y-%m-%d")
                chunk["hour"] = chunk["datetime"].dt.floor("h")

                hourly = chunk.groupby(["day", "hour"], as_index=False).agg(
                    household=("house_kwh", "sum"),
                    kitchen=("kitchen_kwh", "sum"),
                    laundry=("laundry_kwh", "sum"),
                    water_ac=("water_ac_kwh", "sum"),
                    microwave=("microwave_kwh", "sum"),
                    other_kitchen=("other_kitchen_kwh", "sum"),
                    washing_machine=("washing_machine_kwh", "sum"),
                    other_laundry=("other_laundry_kwh", "sum"),
                    water_heater=("water_heater_kwh", "sum"),
                    ac=("ac_kwh", "sum"),
                    other=("other_kwh", "sum"),
                    readings=("house_kwh", "count")
                )
                hourly_parts.append(hourly)

        if not hourly_parts:
            raise ValueError("No valid numeric readings were found in the dataset.")

        hourly_df = pd.concat(hourly_parts, ignore_index=True)
        hourly_df = hourly_df.groupby(["day", "hour"], as_index=False).agg(
            household=("household", "sum"),
            kitchen=("kitchen", "sum"),
            laundry=("laundry", "sum"),
            water_ac=("water_ac", "sum"),
            microwave=("microwave", "sum"),
            other_kitchen=("other_kitchen", "sum"),
            washing_machine=("washing_machine", "sum"),
            other_laundry=("other_laundry", "sum"),
            water_heater=("water_heater", "sum"),
            ac=("ac", "sum"),
            other=("other", "sum"),
            readings=("readings", "sum")
        )
        hourly_df["hour"] = pd.to_datetime(hourly_df["hour"])
        daily_df = hourly_df.groupby("day", as_index=False).agg(
            household=("household", "sum"),
            kitchen=("kitchen", "sum"),
            laundry=("laundry", "sum"),
            water_ac=("water_ac", "sum"),
            microwave=("microwave", "sum"),
            other_kitchen=("other_kitchen", "sum"),
            washing_machine=("washing_machine", "sum"),
            other_laundry=("other_laundry", "sum"),
            water_heater=("water_heater", "sum"),
            ac=("ac", "sum"),
            other=("other", "sum"),
            readings=("readings", "sum")
        )
        daily_df["day"] = pd.to_datetime(daily_df["day"])
        return daily_df.sort_values("day"), hourly_df.sort_values("hour"), total_rows, valid_rows

print("Loading and processing the dataset. This may take a little time...")
daily_data, hourly_data, total_source_rows, valid_source_rows = load_dataset(ZIP_PATH)
DATA_START = daily_data["day"].min().date()
DATA_END = daily_data["day"].max().date()
LATEST_DAY = DATA_END
print("Dataset loaded successfully.")
print(f"Valid readings: {valid_source_rows:,} / {total_source_rows:,}")

# The appliance-level splits below are ESTIMATES, not direct sensor readings.
# The original dataset measures kitchen, laundry, and water-heater+AC groups only.
MEASURES = {
    "Whole Household": ("household", "Measured whole-household active energy"),
    "Microwave (estimated)": ("microwave", "Estimated 50% share of kitchen sub-metering"),
    "Other Kitchen Appliances (estimated)": ("other_kitchen", "Estimated 50% share of kitchen sub-metering"),
    "Washing Machine (estimated)": ("washing_machine", "Estimated 80% share of laundry sub-metering"),
    "Other Laundry Appliances (estimated)": ("other_laundry", "Estimated 20% share of laundry sub-metering"),
    "Water Heater (estimated)": ("water_heater", "Estimated 50% share of combined water-heater+AC sub-metering"),
    "AC (estimated)": ("ac", "Estimated 50% share of combined water-heater+AC sub-metering"),
    "Other Household Loads": ("other", "Calculated unallocated household load")
}
TARIFF = 8.0  # Editable illustrative tariff in ₹/kWh

# Stable URL slugs avoid broken links caused by spaces and '+' in device names.
DEVICE_SLUGS = {
    "whole-household": "Whole Household",
    "microwave": "Microwave (estimated)",
    "other-kitchen": "Other Kitchen Appliances (estimated)",
    "washing-machine": "Washing Machine (estimated)",
    "other-laundry": "Other Laundry Appliances (estimated)",
    "water-heater": "Water Heater (estimated)",
    "ac": "AC (estimated)",
    "other-loads": "Other Household Loads"
}
DEVICE_URLS = {name: slug for slug, name in DEVICE_SLUGS.items()}

def nice(value):
    return f"{float(value):,.2f}"

def get_measure(device):
    return MEASURES.get(device, MEASURES["Whole Household"])[0]

def get_period_data(device, period):
    col = get_measure(device)
    if period == "today":
        subset = daily_data.tail(1)
        grouped = pd.Series([float(subset[col].sum())], index=["Daily total"])
        title = "Daily consumption"
    elif period == "week":
        subset = daily_data.tail(7)
        grouped = pd.Series(subset[col].tolist(), index=[f"Day {i+1}" for i in range(len(subset))])
        title = "Weekly consumption"
    elif period == "month":
        subset = daily_data.tail(30)
        grouped = pd.Series(subset[col].tolist(), index=[f"Day {i+1}" for i in range(len(subset))])
        title = "Monthly consumption"
    else:
        temp = daily_data.copy()
        temp["month_number"] = temp["day"].dt.month
        grouped = temp.groupby("month_number")[col].sum()
        grouped.index = [f"Month {int(i)}" for i in grouped.index]
        title = "Yearly consumption"
    labels = [str(x) for x in grouped.index.tolist()]
    values = [round(float(x), 4) for x in grouped.tolist()]
    if not values:
        labels, values = ["No readings"], [0.0]
    return labels, values, title

def get_summary(device):
    col = get_measure(device)
    latest = daily_data.tail(1)
    total = float(latest[col].sum()) if not latest.empty else 0.0
    return total, float(daily_data[col].max())

# -------------------- 2. USER DATABASE --------------------

# Free hosting has temporary storage; manual entries may reset after a restart.
DB_PATH = os.environ.get("DB_PATH", "/tmp/smart_energy_dashboard_users.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_database():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS manual_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            device TEXT NOT NULL,
            kwh REAL NOT NULL,
            entry_time TEXT NOT NULL,
            limit_kwh REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

initialize_database()

# -------------------- 3. FLASK APPLICATION --------------------

app = Flask(__name__)
app.secret_key = os.environ.get("DASHBOARD_SECRET", "smart-energy-dashboard-secret")

BASE = """
<!DOCTYPE html><html><head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Arial,sans-serif;background:#f3f7f5;color:#243b32}
header{background:#176b57;color:white;padding:20px;text-align:center}
.container{width:92%;max-width:1050px;margin:25px auto}
.card,.stat,.device{background:white;padding:22px;margin:14px 0;border-radius:15px;box-shadow:0 3px 12px rgba(0,0,0,.06)}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}
.stat{text-align:center;margin:0;padding:22px 12px}
.stat h2{color:#176b57;overflow-wrap:anywhere}
button,.btn{background:#176b57;color:white;padding:13px 22px;border:0;border-radius:9px;cursor:pointer;text-decoration:none;display:inline-block;margin:7px 4px;font-size:15px}
button:hover,.btn:hover{background:#10503f}
input,select{width:100%;padding:13px;margin:10px 0 18px;border:1px solid #cbd8d1;border-radius:8px;font-size:16px}
label{font-weight:bold}
.device-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}
.device{text-align:center;padding:25px 10px;margin:0;display:block;text-decoration:none;color:#176b57;font-weight:bold;font-size:17px}
.device a{text-decoration:none;color:#176b57;font-weight:bold;font-size:18px}
canvas{max-height:350px}
.normal{background:#d9f5e5;color:#176b57;padding:18px;border-radius:10px;text-align:center}
.danger{background:#ffdddd;color:#b00020;padding:18px;border-radius:10px;text-align:center}
.small{color:#777;font-size:13px;line-height:1.5}
.note{background:#fff8df;padding:14px;border-radius:10px;line-height:1.5}
@media(max-width:650px){.cards{grid-template-columns:1fr}.device-grid{grid-template-columns:repeat(2,1fr)}.container{width:94%}}
</style></head><body>
<header><h2>⚡ Smart Energy Dashboard</h2><p>Monitor. Analyse. Save Energy.</p></header>
<div class="container">{{ body|safe }}</div></body></html>
"""

def page(content, title="Smart Energy Dashboard"):
    return render_template_string(BASE, body=Markup(content), title=title)

def require_user():
    return session.get("username")

# -------------------- PAGE 1: WELCOME --------------------

@app.route("/", methods=["GET", "POST"])
def welcome():
    if request.method == "POST":
        username = request.form.get("name", "").strip()
        if username:
            session["username"] = username
            return redirect(url_for("home"))
    if require_user():
        return redirect(url_for("home"))
    return page("""
    <div class="card"><h2>Welcome to Smart Energy! ⚡</h2>
    <p>Explore household electricity consumption and device-wise estimates.</p>
    <form method="POST"><label>Enter Your Name</label>
    <input name="name" placeholder="Your name" required>
    <button type="submit">Next →</button></form></div>
    """)

# -------------------- PAGE 2: HOME --------------------

@app.route("/home")
def home():
    username = require_user()
    if not username: return redirect("/")
    total, top_value = get_summary("Whole Household")
    latest = daily_data.tail(1)
    kitchen = float(latest["kitchen"].sum())
    laundry = float(latest["laundry"].sum())
    water_ac = float(latest["water_ac"].sum())
    content = render_template_string("""
    <h2>Welcome, {{ username }}! 👋</h2>
    <div class="cards">
      <div class="stat"><h2>{{ total }}</h2><p>Household Consumption</p><small>kWh</small></div>
      <div class="stat"><h2>{{ top_value }}</h2><p>Highest daily usage</p><small>kWh in dataset</small></div>
      <div class="stat"><h2>{{ categories }}</h2><p>Available Categories</p><small>Measured and estimated</small></div>
    </div>
    <div class="card"><h3>Measured sub-meter totals</h3>
      <p>Kitchen: <b>{{ kitchen }} kWh</b></p>
      <p>Laundry room: <b>{{ laundry }} kWh</b></p>
      <p>Water heater + AC combined: <b>{{ water_ac }} kWh</b></p>
      <a class="btn" href="/analytics">📊 Analytics</a>
      <a class="btn" href="/devices">Explore Devices →</a>
      <a class="btn" href="/entry">＋ Add Manual Reading</a>
      <a class="btn" href="/manual">View Manual Readings</a>
      <a class="btn" href="/logout">Logout</a>
    </div>
    """, username=username, total=nice(total), top_value=nice(top_value),
       categories=len(MEASURES), kitchen=nice(kitchen), laundry=nice(laundry), water_ac=nice(water_ac))
    return page(content)

# -------------------- PAGE 3: OVERALL ANALYTICS --------------------

@app.route("/analytics")
def analytics():
    if not require_user(): return redirect("/")
    temp = daily_data.copy()
    temp["month_number"] = temp["day"].dt.month
    monthly = temp.groupby("month_number")["household"].sum()
    labels = [f"Month {int(i)}" for i in monthly.index]
    values = [round(float(x), 3) for x in monthly.tolist()]
    recent = daily_data.tail(30)
    day_labels = [f"Day {i+1}" for i in range(len(recent))]
    day_values = [round(float(x), 3) for x in recent["household"].tolist()]
    content = render_template_string("""
    <h2>Household Energy Analytics 📊</h2>
    <div class="card"><h3>Monthly household consumption</h3><canvas id="monthly"></canvas></div>
    <div class="card"><h3>Recent daily consumption</h3><canvas id="daily"></canvas></div>
    <a class="btn" href="/home">⬅ Back</a><a class="btn" href="/devices">Explore Devices →</a>
    <script>
    new Chart(document.getElementById('monthly'),{type:'bar',data:{labels:{{ labels|tojson }},
    datasets:[{label:'Household energy (kWh)',data:{{ values|tojson }},backgroundColor:'#269879',borderRadius:6}]},
    options:{responsive:true,scales:{y:{beginAtZero:true,title:{display:true,text:'kWh'}}}}});
    new Chart(document.getElementById('daily'),{type:'line',data:{labels:{{ day_labels|tojson }},
    datasets:[{label:'Household energy (kWh)',data:{{ day_values|tojson }},borderColor:'#176b57',backgroundColor:'rgba(38,152,121,.15)',fill:true,tension:.25}]},
    options:{responsive:true,scales:{y:{beginAtZero:true,title:{display:true,text:'kWh'}}}}});
    </script>
    """, labels=labels, values=values, day_labels=day_labels, day_values=day_values)
    return page(content)

# -------------------- PAGE 4: DEVICE SELECTION --------------------

@app.route("/devices")
def devices():
    if not require_user(): return redirect("/")
    icons = {
        "Whole Household":"🏠", "Microwave (estimated)":"🍲",
        "Other Kitchen Appliances (estimated)":"🍳", "Washing Machine (estimated)":"🧺",
        "Other Laundry Appliances (estimated)":"👕", "Water Heater (estimated)":"🚿",
        "AC (estimated)":"❄️", "Other Household Loads":"⚡"
    }
    cards = ""
    for slug, name in DEVICE_SLUGS.items():
        cards += f'<a class="device" href="/period/{slug}">{icons[name]}<br>{name}</a>'
    content = """
    <h2>Select a Device</h2>
    <p>Choose a category to view its energy consumption.</p>
    <div class="note"><b>About estimated appliance values:</b> The source has room-level sub-meters, not individual appliance sensors.
    Kitchen is split 50/50 between Microwave and Other Kitchen Appliances; Laundry is split 80/20 between Washing Machine and Other Laundry Appliances;
    combined Water Heater + AC is split 50/50. These are assumptions for the project demonstration, not measured appliance-level facts.</div>
    <div class="device-grid">""" + cards + """</div>
    <a class="btn" href="/home">⬅ Back</a>"""
    return page(content)

# -------------------- PAGE 5: PERIOD SELECTION --------------------

@app.route("/period/<slug>")
def period(slug):
    if not require_user(): return redirect("/")
    device = DEVICE_SLUGS.get(slug)
    if not device: return redirect("/devices")
    content = render_template_string("""
    <h2>{{ device }} Analysis</h2>
    <div class="card"><h3>Select Period</h3>
      <a class="btn" href="/history/{{ slug }}/today">Daily</a>
      <a class="btn" href="/history/{{ slug }}/week">Weekly</a>
      <a class="btn" href="/history/{{ slug }}/month">Monthly</a>
      <a class="btn" href="/history/{{ slug }}/year">Yearly</a>
    </div>
    <a class="btn" href="/devices">⬅ Back</a>
    """, device=device, slug=slug)
    return page(content)

# -------------------- PAGE 6: HISTORY AND GRAPHS --------------------

@app.route("/history/<slug>/<period_name>")
def history(slug, period_name):
    if not require_user(): return redirect("/")
    device = DEVICE_SLUGS.get(slug)
    if not device: return redirect("/devices")
    if period_name not in ("today", "week", "month", "year"):
        return redirect(url_for("period", slug=slug))
    labels, values, title = get_period_data(device, period_name)
    total = sum(values) if values and labels != ["No readings"] else 0.0
    valid = labels != ["No readings"]
    highest_label = labels[values.index(max(values))] if valid else "No readings"
    highest_value = max(values) if valid else 0.0
    measure_note = MEASURES[device][1]
    content = render_template_string("""
    <h2>{{ device }} Usage Analytics</h2>
    <div class="note"><b>Data category:</b> {{ measure_note }}</div>
    <div class="card"><h3>Change Period</h3>
      <a class="btn" href="/history/{{ slug }}/today">Daily</a>
      <a class="btn" href="/history/{{ slug }}/week">Weekly</a>
      <a class="btn" href="/history/{{ slug }}/month">Monthly</a>
      <a class="btn" href="/history/{{ slug }}/year">Yearly</a>
    </div>
    <div class="cards">
      <div class="stat"><h2>{{ total }}</h2><p>Total kWh</p></div>
      <div class="stat"><h2>{{ highest_label }}</h2><p>Highest usage period</p></div>
      <div class="stat"><h2>{{ highest_value }}</h2><p>Highest usage (kWh)</p></div>
    </div>
    <div class="card"><h3>{{ title }}</h3><canvas id="usageChart"></canvas></div>
    <a class="btn" href="/period/{{ slug }}">⬅ Back</a><a class="btn" href="/home">🏠 Home</a>
    <script>
    new Chart(document.getElementById('usageChart'),{type:'bar',data:{labels:{{ labels|tojson }},
    datasets:[{label:'Energy consumption (kWh)',data:{{ values|tojson }},backgroundColor:'#269879',borderRadius:6}]},
    options:{responsive:true,scales:{y:{beginAtZero:true,title:{display:true,text:'Energy (kWh)'}}}}});
    </script>
    """, device=device, slug=slug, title=title, labels=labels, values=values,
       total=nice(total), highest_label=highest_label, highest_value=nice(highest_value),
       measure_note=measure_note)
    return page(content)

# -------------------- PAGE 7: MANUAL READING (OPTIONAL) --------------------

@app.route("/entry", methods=["GET", "POST"])
def entry():
    username = require_user()
    if not username: return redirect("/")
    message = ""
    if request.method == "POST":
        try:
            device = request.form["device"]
            kwh = float(request.form["kwh"])
            limit = float(request.form["limit"])
            if device not in MEASURES or kwh <= 0 or limit <= 0:
                raise ValueError
            conn = get_db()
            conn.execute("INSERT INTO manual_usage(username,device,kwh,entry_time,limit_kwh) VALUES(?,?,?,?,?)",
                         (username, device, kwh, datetime.now().isoformat(timespec="minutes"), limit))
            conn.commit()
            conn.close()
            return redirect("/manual")
        except Exception:
            message = "Please enter valid positive values."
    content = render_template_string("""
    <h2>Add Your Own Meter Reading</h2>
    <div class="note">Manual entries are stored separately from the dataset.</div>
    <div class="card"><form method="POST">
      <label>Device / category</label><select name="device">
      {% for d in devices %}<option>{{ d }}</option>{% endfor %}</select>
      <label>Consumption (kWh)</label><input type="number" name="kwh" min="0.01" step="0.01" required>
      <label>Alert limit (kWh)</label><input type="number" name="limit" min="0.01" step="0.01" required>
      <button type="submit">Save Reading</button></form>{{ message }}</div>
    <a class="btn" href="/home">⬅ Home</a>
    """, devices=list(MEASURES.keys()), message=message)
    return page(content)

@app.route("/manual")
def manual():
    username = require_user()
    if not username: return redirect("/")
    conn = get_db()
    rows = conn.execute("SELECT * FROM manual_usage WHERE username=? ORDER BY entry_time DESC LIMIT 100",
                        (username,)).fetchall()
    conn.close()
    if rows:
        table = "<div class='card'><h3>Your manually entered readings</h3><table width='100%' cellpadding='8'><tr><th>Category</th><th>kWh</th><th>Limit</th><th>Status</th></tr>"
        for r in rows:
            status = "⚠️ Limit exceeded" if r["kwh"] > r["limit_kwh"] else "Within limit"
            table += f"<tr><td>{r['device']}</td><td>{r['kwh']:.2f}</td><td>{r['limit_kwh']:.2f}</td><td>{status}</td></tr>"
        table += "</table></div>"
    else:
        table = "<div class='card'>No manual readings entered yet.</div>"
    return page("<h2>Manual Readings & Alerts</h2>" + table +
                "<a class='btn' href='/entry'>+ Add Reading</a><a class='btn' href='/home'>Home</a>")

# -------------------- LOGOUT AND START --------------------

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__ == "__main__":
    # Local testing only. Render starts the app with Gunicorn.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
