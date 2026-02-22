"""
MediShield Pro - Flask API Backend
Serves ML predictions for health insurance cost estimation.
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
import json
import os
import random

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# Local DB for leads
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///leads.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database Model
class Inquiry(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100))
    mobile = db.Column(db.String(15))
    email = db.Column(db.String(100))
    pincode = db.Column(db.String(10))
    location = db.Column(db.String(100))
    gender = db.Column(db.String(10))
    members_count = db.Column(db.Integer)
    members_json = db.Column(db.Text)  # Stores detailed member info as JSON string
    conditions_json = db.Column(db.Text)
    is_smoker = db.Column(db.Boolean)
    bmi = db.Column(db.Float)
    annual_income = db.Column(db.Float)
    sum_insured = db.Column(db.Integer)
    tenure = db.Column(db.Integer)
    predicted_premium = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'full_name': self.full_name,
            'mobile': self.mobile,
            'email': self.email,
            'pincode': self.pincode,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M:%S')
        }

# Create database tables
with app.app_context():
    db.create_all()

# Mock OTP storage
TEMP_OTPS = {}

@app.route('/api/send-otp', methods=['POST'])
def send_otp():
    """Generate and store a random OTP."""
    data = request.get_json()
    mobile = data.get('mobile')
    if not mobile or len(mobile) < 10:
        return jsonify({'success': False, 'message': 'Invalid mobile number'}), 400

    otp = str(random.randint(1000, 9999))
    TEMP_OTPS[mobile] = otp
    print(f"🔑 [SECURITY] OTP for {mobile}: {otp}")

    return jsonify({
        'success': True,
        'message': 'OTP sent successfully',
        'otp_debug': otp # In a real app, this would NOT be in the response
    })

@app.route('/api/verify-otp', methods=['POST'])
def verify_otp():
    """Verify the provided OTP."""
    data = request.get_json()
    mobile = data.get('mobile')
    otp = data.get('otp')

    if mobile in TEMP_OTPS and TEMP_OTPS[mobile] == otp:
        # OPTIONAL: Clear OTP after successful verification
        # del TEMP_OTPS[mobile]
        return jsonify({'success': True, 'message': 'Verification successful'})

    return jsonify({'success': False, 'message': 'Invalid verification code'}), 401

# ML Globals
MODEL, SCALER, FEATURE_COLS, METRICS = None, None, None, None

def load_ml_assets():
    global MODEL, SCALER, FEATURE_COLS, METRICS
    
    try:
        MODEL = joblib.load('models/xgb_insurance_model.pkl')
        SCALER = joblib.load('models/scaler.pkl')
        with open('models/feature_cols.json') as f: FEATURE_COLS = json.load(f)
        with open('models/metrics.json') as f: METRICS = json.load(f)
        print("✅ Model & Scaler loaded.")
        return True
    except:
        print("⚠️ Model assets missing. Run train_model.py first.")
        return False

def prep_features(data):
    age = data.get('age', 30)
    bmi = data.get('bmi', 24.0)
    
    # Simple buckets
    age_grp = min(6, age // 10)
    bmi_grp = 0 if bmi < 18.5 else (1 if bmi < 25 else (2 if bmi < 30 else 3))

    diabetes = data.get('diabetes', 0)
    hypertension = data.get('hypertension', 0)
    smoker = data.get('smoker', 0)
    members = data.get('num_members', 1)
    sum_ins = data.get('sum_insured', 10)

    cond_count = diabetes + hypertension + data.get('heart_disease', 0) + data.get('thyroid', 0) + data.get('asthma', 0)
    
    return {
        'age': age, 'gender': data.get('gender', 0), 'bmi': bmi,
        'num_children': data.get('num_children', 0), 'smoker': smoker,
        'region': data.get('region', 0), 'diabetes': diabetes,
        'hypertension': hypertension, 'heart_disease': data.get('heart_disease', 0),
        'thyroid': data.get('thyroid', 0), 'asthma': data.get('asthma', 0),
        'num_members': members, 'sum_insured': sum_ins, 'tenure': data.get('tenure', 1),
        'city_tier': data.get('city_tier', 2), 'avg_family_age': data.get('avg_family_age', age),
        'age_group': age_grp, 'bmi_category': bmi_grp, 'total_conditions': cond_count,
        'has_condition': 1 if cond_count > 0 else 0, 'age_smoker': age * smoker,
        'bmi_conditions': bmi * cond_count, 'age_conditions': age * cond_count,
        'sum_per_member': sum_ins / max(1, members),
        'risk_score': (age/80*0.3 + bmi/50*0.2 + smoker*0.25 + cond_count/5*0.25)
    }

# ============================================
# Routes
# ============================================

@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_from_directory('.', 'index.html')

@app.route('/api/health')
def health_check():
    """API health check."""
    return jsonify({
        'status': 'ok',
        'model_loaded': MODEL is not None,
        'metrics': METRICS,
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if MODEL is None:
        return jsonify({'success': False, 'error': 'Model offline'}), 500

    try:
        data = request.get_json()
        members = data.get('members', [])
        pincode = data.get('pincode', '')
        
        # Region info
        reg_code, tier = get_loc_info(pincode)
        
        preds = []
        total = 0
        conds = data.get('conditions', [])
        
        for m in members:
            # Prepare inputs
            raw = {
                'age': m['age'],
                'gender': 0 if data.get('gender') == 'male' else 1,
                'bmi': data.get('bmi', 24),
                'num_children': data.get('num_children', 0),
                'smoker': 1 if data.get('smoker') else 0,
                'region': reg_code,
                'diabetes': 1 if 'diabetes' in conds else 0,
                'hypertension': 1 if 'hypertension' in conds else 0,
                'heart_disease': 1 if 'heart' in conds else 0,
                'thyroid': 1 if 'thyroid' in conds else 0,
                'asthma': 1 if 'asthma' in conds else 0,
                'num_members': len(members),
                'sum_insured': data.get('sum_insured', 10),
                'tenure': data.get('tenure', 1),
                'city_tier': tier,
                'avg_family_age': sum(x['age'] for x in members) / len(members)
            }
            
            # Predict
            feat_dict = prep_features(raw)
            df = pd.DataFrame([feat_dict])[FEATURE_COLS]
            scaled = SCALER.transform(df.values)
            val = max(2500, float(MODEL.predict(scaled)[0]))
            
            preds.append({'label': m['label'], 'age': m['age'], 'premium': round(val)})
            total += val

        # Normalize across family
        avg_val = total / len(members)
        
        # Build 3 tiers
        plans = []
        for name, mult, disc in [('MediShield Essential', 0.75, 30), ('MediShield Premier', 1.0, 25), ('MediShield Premier Plus', 1.3, 20)]:
            price = round(avg_val * mult)
            plans.append({
                'name': name, 'premium': price, 'discount': disc,
                'original_price': round(price / (1 - disc/100)),
                'recommended': name == 'MediShield Premier',
                'description': 'Standard Coverage' if mult < 1 else 'Extended Coverage'
            })

        # Save lead
        try:
            lead = Inquiry(
                full_name=data.get('fullName', 'Guest'),
                mobile=data.get('mobile'),
                email=data.get('email'),
                pincode=pincode,
                predicted_premium=round(avg_val)
            )
            db.session.add(lead)
            db.session.commit()
        except: 
            db.session.rollback()

        return jsonify({
            'success': True,
            'plans': plans,
            'prediction_details': {
                'member_premiums': preds,
                'total_members': len(members),
                'bmi': data.get('bmi'),
                'risk_factors': analyze_risks(conds, data.get('smoker'), data.get('bmi'))
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/charts')
def get_charts():
    """Return list of available chart images."""
    charts_dir = 'static/charts'
    if not os.path.exists(charts_dir):
        return jsonify({'charts': []})

    charts = []
    for f in os.listdir(charts_dir):
        if f.endswith('.png'):
            charts.append({
                'name': f.replace('.png', '').replace('_', ' ').title(),
                'url': f'/static/charts/{f}',
            })

    return jsonify({'charts': charts})

@app.route('/api/model-info')
def model_info():
    """Return model information and metrics."""
    if METRICS is None:
        return jsonify({'loaded': False})

    return jsonify({
        'loaded': True,
        'metrics': METRICS,
        'features': FEATURE_COLS,
        'model_type': 'XGBRegressor',
        'training_samples': 50000,
    })

@app.route('/static/charts/<path:filename>')
def serve_chart(filename):
    """Serve chart images."""
    return send_from_directory('static/charts', filename)

# ============================================
# Helper Functions
# ============================================
# Helpers
def get_loc_info(pin):
    if not pin or len(pin) < 2: return 0, 2
    try:
        f2 = int(pin[:2])
        if f2 in [11, 40, 56, 50, 60, 70]: return 0, 1 # Metros
        return (2, 2) if 50 <= f2 <= 69 else (1, 3) 
    except: return 0, 2

def analyze_risks(conds, smoker, bmi):
    out = []
    if 'diabetes' in conds: out.append({'factor': 'Diabetes', 'impact': 'high', 'description': 'Managed risk'})
    if smoker: out.append({'factor': 'Smoker', 'impact': 'high', 'description': 'Standard surcharge'})
    if bmi and bmi > 28: out.append({'factor': 'BMI', 'impact': 'medium', 'description': 'Weight factor'})
    if not out: out.append({'factor': 'Healthy', 'impact': 'positive', 'description': 'No major issues'})
    return out

if __name__ == '__main__':
    if load_ml_assets():
        app.run(debug=True, port=5000)
