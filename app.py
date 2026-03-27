from flask import Flask, render_template, request, send_file
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from datetime import datetime

app = Flask(__name__)

DATA_FOLDER = 'dataset'
MODEL_PATH = 'model/model.pkl'

# ================= LOAD ALL DATA =================
def load_all_data():
    files = [f for f in os.listdir(DATA_FOLDER) if f.endswith('.csv')]
    dfs = []

    for file in files:
        df = pd.read_csv(os.path.join(DATA_FOLDER, file))
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)

    if 'name' in data.columns:
        data = data.drop('name', axis=1)

    return data


# Load model
model = joblib.load(MODEL_PATH)


@app.route('/')
def home():
    return render_template('index.html')


# ================= DASHBOARD =================
@app.route('/dashboard')
def dashboard():
    data = load_all_data()

    os.makedirs('static', exist_ok=True)

    # Charts
    data['status'].value_counts().plot(kind='bar')
    plt.savefig('static/bar.png')
    plt.close()

    data['status'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.savefig('static/pie.png')
    plt.close()

    sns.heatmap(data.corr(), cmap='coolwarm')
    plt.savefig('static/heatmap.png')
    plt.close()

    total = len(data)
    healthy = len(data[data['status'] == 0])
    diseased = len(data[data['status'] == 1])

    return render_template(
        'dashboard.html',
        total=total,
        healthy=healthy,
        diseased=diseased,
        time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )


# ================= PREDICTION =================
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    report_file = None

    if request.method == 'POST':
        try:
            # Simple user inputs
            age = float(request.form['age'])
            tremor = int(request.form['tremor'])
            rigidity = int(request.form['rigidity'])
            balance = int(request.form['balance'])
            sleep = int(request.form['sleep'])

            # Convert to model format (pad with zeros)
            values = [age, tremor, rigidity, balance, sleep]

            # Pad to match model features
            while len(values) < model.n_features_in_:
                values.append(0)

            prediction = model.predict([values])[0]
            result = "🚨 Parkinson Risk Detected" if prediction else "✅ Low Risk"

            # Save report
            os.makedirs('reports', exist_ok=True)
            report_file = f"reports/report_{datetime.now().strftime('%H%M%S')}.csv"

            pd.DataFrame([values]).to_csv(report_file, index=False)

        except Exception as e:
            result = f"Error: {str(e)}"

    return render_template('predict.html', result=result, report=report_file)


# ================= DOWNLOAD =================
@app.route('/download/<path:filename>')
def download(filename):
    return send_file(filename, as_attachment=True)


# ================= RUN =================
if __name__ == '__main__':
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)