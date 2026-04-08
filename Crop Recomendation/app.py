from flask import Flask, render_template, request, redirect, url_for, flash, session, g
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import pickle
import pandas as pd
from datetime import datetime
from werkzeug.utils import secure_filename
import os
import sys
# --------------------------
# Config
# --------------------------
app = Flask(__name__, instance_relative_config=True)
app.config['SECRET_KEY'] = 'change-this-secret-key'
os.makedirs(app.instance_path, exist_ok=True)
DATABASE = os.path.join(app.instance_path, 'app.db')

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'best_crop_modelplant.pkl')
SCALER_PATH = os.path.join(MODELS_DIR, 'scalerplant.pkl')
ENCODER_PATH = os.path.join(MODELS_DIR, 'crop_encoderplant.pkl')
MODEL_PATH1 = os.path.join(MODELS_DIR, 'best_crop_modelsoil.pkl')
SCALER_PATH1 = os.path.join(MODELS_DIR, 'scalersoil.pkl')
ENCODER_PATH1 = os.path.join(MODELS_DIR, 'crop_encodersoil.pkl')
FEATURES = ['Temperature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium',
            'Phosphorous']

SOIL_TYPES = ['Black','Clayey','Loamy','Red','Sandy']

# --------------------------
# DB helpers
# --------------------------
def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exc):
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    db.execute("""
        CREATE TABLE IF NOT EXISTS admin (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        );
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS fertilizers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            crop TEXT NOT NULL,
            fertilizer TEXT NOT NULL,
            dosage TEXT,
            notes TEXT,
            fphoto TEXT,
            created_at TEXT NOT NULL
        );
    """)
    # create default admin if none
    cur = db.execute("SELECT COUNT(*) as c FROM admin")
    if cur.fetchone()['c'] == 0:
        db.execute(
            "INSERT INTO admin(username, password_hash) VALUES (?, ?)",
            ("admin", generate_password_hash("admin123"))
        )
    db.commit()

with app.app_context():
    init_db()

# --------------------------
# Model loading (optional)
# --------------------------
def load_artifacts():
    model = scaler = enc = None
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
        if os.path.exists(SCALER_PATH):
            with open(SCALER_PATH, 'rb') as f:
                scaler = pickle.load(f)
        if os.path.exists(ENCODER_PATH):
            with open(ENCODER_PATH, 'rb') as f:
                enc = pickle.load(f)
    except Exception as e:
        print("Artifact load error:", e)
        model = scaler = enc = None
    return model, scaler, enc

def load_artifacts1():
    model = scaler = enc = None
    try:
        if os.path.exists(MODEL_PATH1):
            with open(MODEL_PATH1, 'rb') as f:
                model = pickle.load(f)
        if os.path.exists(SCALER_PATH1):
            with open(SCALER_PATH1, 'rb') as f:
                scaler = pickle.load(f)
        if os.path.exists(ENCODER_PATH1):
            with open(ENCODER_PATH1, 'rb') as f:
                enc = pickle.load(f)
    except Exception as e:
        print("Artifact load error:", e)
        model = scaler = enc = None
    return model, scaler, enc



MODEL, SCALER, CROP_ENCODER = load_artifacts()
MODEL1, SCALER1, CROP_ENCODER1 = load_artifacts1()
# --------------------------
# Fallback rule-based predictor (when pkl files are missing)
# --------------------------
def simple_rule_based_predict(row):
    # Very naive thresholds just to keep app working without model
    N, P, K = float(row['Nitrogen']), float(row['Phosphorous']), float(row['Potassium'])
    moisture = float(row['Moisture'])
    temp = float(row['Temperature'])
    hum = float(row['Humidity'])
    soil = str(row['Soil Type']).strip()

    if soil in ('Clay', 'Loamy') and moisture > 50 and hum > 60 and 20 <= temp <= 35:
        return 'Rice'
    if soil in ('Sandy', 'Loamy') and 10 <= temp <= 25 and N >= 60 and P >= 40 and K >= 40:
        return 'Wheat'
    if soil in ('Loamy', 'Silt') and 18 <= temp <= 32 and K >= 50:
        return 'Maize'
    if soil in ('Chalky', 'Sandy') and P >= 45:
        return 'Cotton'
    return 'Millet'

# --------------------------
# Prediction util
# --------------------------
def predict_crop(input_dict):
    cropsname=['Barley','Cotton','Ground Nuts','Maize','Millets','Oil seeds','Paddy','Pulses','Sugarcane','Tobacco','Wheat']
    # Ensure all features present
    for f in FEATURES:
        if f not in input_dict:
            input_dict[f] = 0

    # Prepare DataFrame (keep Soil Type as is; model/scaler expected to handle it)
    df = pd.DataFrame([input_dict])

    # If we have artifacts, use them; else fallback
    if MODEL is not None and SCALER is not None and CROP_ENCODER is not None:
        # If your pipeline expects only numeric features, ensure categorical is encoded
        # Here we assume your scaler/model were trained on exactly FEATURES order and handle Soil Type.
        # If not, adapt this section to your training pipeline.
        try:
            # Align order
            df = df[FEATURES]
            X_scaled = SCALER.transform(df)
            y_pred = MODEL.predict(X_scaled)
            crop = CROP_ENCODER.inverse_transform([y_pred[0]])[0]
            crop=cropsname[crop]
            return crop
        except Exception as e:
            print("Model predict error, using fallback:", e)
            return simple_rule_based_predict(input_dict)
    else:
        return simple_rule_based_predict(input_dict)

def predict_soil(input_dict):
    cropsname=['Black','Clayey','Loamy','Red','Sandy']
    # Ensure all features present
    for f in FEATURES:
        if f not in input_dict:
            input_dict[f] = 0

    # Prepare DataFrame (keep Soil Type as is; model/scaler expected to handle it)
    df = pd.DataFrame([input_dict])

    # If we have artifacts, use them; else fallback
    if MODEL1 is not None and SCALER1 is not None and CROP_ENCODER1 is not None:
        # If your pipeline expects only numeric features, ensure categorical is encoded
        # Here we assume your scaler/model were trained on exactly FEATURES order and handle Soil Type.
        # If not, adapt this section to your training pipeline.
        try:
            # Align order
            df = df[FEATURES]
            X_scaled = SCALER1.transform(df)
            y_pred = MODEL1.predict(X_scaled)
            crop = CROP_ENCODER1.inverse_transform([y_pred[0]])[0]
            crop=cropsname[crop]
            return crop
        except Exception as e:
            print("Model predict error, using fallback:", e)
            return simple_rule_based_predict(input_dict)
    else:
        return simple_rule_based_predict(input_dict)

# --------------------------
# Routes (Public/User)
# --------------------------
@app.route('/', methods=['GET'])
def home():
    return redirect(url_for('admin_login'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    predictions = None
    fertilizers = []
    form = {k: '' for k in FEATURES}
    if request.method == 'POST':
        # Collect and coerce values
        form['Temperature'] = request.form.get('Temperature', '').strip()
        form['Humidity'] = request.form.get('Humidity', '').strip()
        form['Moisture'] = request.form.get('Moisture', '').strip()
        form['Nitrogen'] = request.form.get('Nitrogen', '').strip()
        form['Potassium'] = request.form.get('Potassium', '').strip()
        form['Phosphorous'] = request.form.get('Phosphorous', '').strip()

        # Basic validation
        #try:
        nums = ['Temperature','Humidity','Moisture','Nitrogen','Potassium','Phosphorous']
        for n in nums:
            form[n] = float(form[n])
            # Soil type sanity
        #if form['Soil Type'] not in SOIL_TYPES:
            #flash('Please select a valid Soil Type.', 'error')
            #return render_template('predict.html',  prediction=None, fertilizers=[],predictions=None,form=form)
        #except Exception:
        #flash('Please fill all numeric fields correctly.', 'error')
        #return render_template('predict.html', prediction=None, fertilizers=[],predictions=None,form=form)

        prediction = predict_crop({
            'Temperature': form['Temperature'],
            'Humidity': form['Humidity'],
            'Moisture': form['Moisture'],
            'Nitrogen': form['Nitrogen'],
            'Potassium': form['Potassium'],
            'Phosphorous': form['Phosphorous']
        })
        predictions = predict_soil({
            'Temperature': form['Temperature'],
            'Humidity': form['Humidity'],
            'Moisture': form['Moisture'],
            'Nitrogen': form['Nitrogen'],
            'Potassium': form['Potassium'],
            'Phosphorous': form['Phosphorous']
        })

        # Fetch fertilizers for predicted crop (case-insensitive)
        db = get_db()
        cur = db.execute("""
            SELECT id, crop, fertilizer, dosage, notes, fphoto,created_at
            FROM fertilizers
            WHERE LOWER(crop) = LOWER(?)
            ORDER BY created_at DESC
        """, (prediction,))
        fertilizers = cur.fetchall()
        print(fertilizers)

    return render_template('predict.html',
                           prediction=prediction,
                           predictions=predictions,
                           fertilizers=fertilizers,
                           form=form)

# --------------------------
# Admin Auth
# --------------------------
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('username','').strip()
        password = request.form.get('password','').strip()
        db = get_db()
        cur = db.execute("SELECT * FROM admin WHERE username = ?", (username,))
        row = cur.fetchone()
        if row and check_password_hash(row['password_hash'], password) and username=="admin":
            session['admin_id'] = row['id']
            session['admin_username'] = row['username']
            return redirect(url_for('admin_dashboard'))
        if row and check_password_hash(row['password_hash'], password) and username!="admin":
            session['user_id'] = row['id']
            session['username'] = row['username']
            return redirect(url_for('predict'))
        flash('Invalid credentials', 'error')
    return render_template('admin_login.html')

@app.route('/admin/register', methods=['GET', 'POST'])
def admin_register():
    if request.method == 'POST':
        username = request.form.get('username','').strip()
        password = request.form.get('password','').strip()
        db = get_db()
        cur = db.execute("INSERT INTO admin(username, password_hash) VALUES (?, ?)",
            (username, generate_password_hash(password)))
        db.commit()
        return redirect(url_for('admin_login'))
    flash('Invalid credentials', 'error')
    return render_template('admin_register.html')


@app.route('/admin/logout')
def admin_logout():
    session.clear()
    return redirect(url_for('admin_login'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('admin_login'))

def admin_required():
    return 'admin_id' in session

# --------------------------
# Admin pages
# --------------------------
@app.route('/admin')
def admin_dashboard():
    if not admin_required():
        return redirect(url_for('admin_login'))
    return render_template('admin_dashboard.html', username=session.get('admin_username'))

@app.route('/admin/fertilizers')
def list_fertilizers():
    if not admin_required():
        return redirect(url_for('admin_login'))
    db = get_db()
    cur = db.execute("SELECT * FROM fertilizers ORDER BY created_at DESC")
    rows = cur.fetchall()
    return render_template('list_fertilizers.html', rows=rows)

@app.route('/admin/fertilizers/new', methods=['GET', 'POST'])
def add_fertilizer():
    if not admin_required():
        return redirect(url_for('admin_login'))
    if request.method == 'POST':
        f = request.files['file']
        print('testing')

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        file_path = os.path.join(
            basepath, 'static/uploads', secure_filename(f.filename))
        f.save(file_path)
        crop = request.form.get('crop','').strip()
        fertilizer = request.form.get('fertilizer','').strip()
        dosage = request.form.get('dosage','').strip()
        notes = request.form.get('notes','').strip()
        if not crop or not fertilizer:
            flash('Crop and Fertilizer are required.', 'error')
            return render_template('add_fertilizer.html', crop=crop, fertilizer=fertilizer, dosage=dosage, notes=notes)
        db = get_db()
        db.execute("""
            INSERT INTO fertilizers(crop, fertilizer, dosage, notes,fphoto, created_at)
            VALUES (?, ?, ?, ?, ?,?)
        """, (crop, fertilizer, dosage, notes,f.filename, datetime.now().isoformat(timespec='seconds')))
        db.commit()
        flash('Fertilizer added successfully.', 'success')
        return redirect(url_for('list_fertilizers'))
    return render_template('add_fertilizer.html')

@app.route('/admin/fertilizers/<int:fid>/delete', methods=['POST'])
def delete_fertilizer(fid):
    if not admin_required():
        return redirect(url_for('admin_login'))
    db = get_db()
    db.execute("DELETE FROM fertilizers WHERE id = ?", (fid,))
    db.commit()
    flash('Deleted.', 'success')
    return redirect(url_for('list_fertilizers'))

# --------------------------
# Run
# --------------------------
if __name__ == '__main__':
    app.run(debug=True)
