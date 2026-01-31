from flask import Flask, render_template, request, redirect, session, flash, Response
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
import pickle
import secrets
import csv
from io import StringIO  # for in-memory CSV generation

# --- Initialize Flask ---
app = Flask(__name__)

# --- Secure secret key ---
app.secret_key = secrets.token_hex(16)
app.permanent_session_lifetime = timedelta(days=7)

# -- Load ML model --
model = pickle.load(open("stress_model.pkl", "rb"))

# --Database setup--
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///stress_data.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --Database models--
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    entries = db.relationship('StressEntry', backref='user', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

class StressEntry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    heart_rate = db.Column(db.Float, nullable=False)
    sleep_hours = db.Column(db.Float, nullable=False)
    work_hours = db.Column(db.Float, nullable=False)
    mood = db.Column(db.Float, nullable=False)
    stress_prediction = db.Column(db.String(50), nullable=False)
    date_created = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

# -- Routes --

@app.route('/')
def home():
    return render_template("index.html")

# -- Registration --
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash("Email already registered!", "error")
            return redirect('/register')

        if len(password) < 6:
            flash("Password must be at least 6 characters long", "error")
            return redirect('/register')

        new_user = User(email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash("Account created successfully! Please login.", "success")
        return redirect('/login')

    return render_template('register.html')

# -- Login --
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            session['user_id'] = user.id
            session.permanent = True
            flash("Logged in successfully!", "success")
            return redirect('/')
        else:
            flash("Invalid email or password", "error")
            return redirect('/login')

    return render_template('login.html')

# -- Logout --
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect('/login')

# -- Predict Stress --
@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return redirect('/login')

    heart_rate = float(request.form['heart_rate'])
    sleep_hours = float(request.form['sleep_hours'])
    work_hours = float(request.form['work_hours'])
    mood = float(request.form['mood'])

    prediction = model.predict([[heart_rate, sleep_hours, work_hours, mood]])[0]
    result = "Stressed 😟" if prediction == 1 else "Not Stressed 😊"

    new_entry = StressEntry(
        heart_rate=heart_rate,
        sleep_hours=sleep_hours,
        work_hours=work_hours,
        mood=mood,
        stress_prediction=result,
        user_id=session['user_id']
    )
    db.session.add(new_entry)
    db.session.commit()

    return render_template("result.html", result=result)

# -- View History --
@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect('/login')

    start_date = request.args.get('start')
    end_date = request.args.get('end')

    query = StressEntry.query.filter_by(user_id=session['user_id'])

    if start_date:
        query = query.filter(StressEntry.date_created >= start_date)
    if end_date:
        query = query.filter(StressEntry.date_created <= end_date)

    entries = query.order_by(StressEntry.date_created.asc()).all()

    total_entries = len(entries)
    stressed_count = sum(1 for e in entries if "Stressed" in e.stress_prediction)
    not_stressed_count = total_entries - stressed_count

    chart_labels = [e.date_created.strftime("%Y-%m-%d") for e in entries]
    chart_data = [0 if "Not Stressed" in e.stress_prediction else 1 for e in entries]

    return render_template(
        "history.html",
        entries=entries,
        total_entries=total_entries,
        stressed_count=stressed_count,
        not_stressed_count=not_stressed_count,
        chart_labels=chart_labels,
        chart_data=chart_data
    )

# -- Download History CSV --
@app.route('/download_history')
def download_history():
    if 'user_id' not in session:
        return redirect('/login')

    entries = StressEntry.query.filter_by(user_id=session['user_id']).order_by(StressEntry.date_created.asc()).all()

    def generate():
        output = StringIO()
        writer = csv.writer(output)

        # Header
        writer.writerow(['Date', 'Heart Rate', 'Sleep Hours', 'Work Hours', 'Mood', 'Prediction'])
        yield output.getvalue()
        output.seek(0)
        output.truncate(0)

        # Rows
        for e in entries:
            writer.writerow([
                e.date_created.strftime("%Y-%m-%d %H:%M:%S"),
                e.heart_rate,
                e.sleep_hours,
                e.work_hours,
                e.mood,
                e.stress_prediction
            ])
            yield output.getvalue()
            output.seek(0)
            output.truncate(0)

    return Response(
        generate(),
        mimetype='text/csv',
        headers={"Content-Disposition": "attachment;filename=stress_history.csv"}
    )

# -- Delete Entry --
@app.route('/delete/<int:entry_id>', methods=['POST'])
def delete(entry_id):
    if 'user_id' not in session:
        return redirect('/login')

    entry = StressEntry.query.filter_by(id=entry_id, user_id=session['user_id']).first()
    if entry:
        db.session.delete(entry)
        db.session.commit()
        flash("Entry deleted successfully.", "success")
    else:
        flash("Entry not found or not authorized.", "error")
    return redirect('/history')

# ---- Run app ----
if __name__ == "__main__":
    with app.app_context():
        db.create_all()  # creates tables if not exist
    app.run(debug=True)