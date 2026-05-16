from flask import *
import sqlite3
from tensorflow.keras.applications.vgg19 import preprocess_input
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import joblib
import pandas as pd
# Flask app
app = Flask(__name__)
MODEL_PATH = "resnet101_model.h5"
app.secret_key = 'your_very_secret_key_123!'
# Load the model
model = load_model(MODEL_PATH)

# Class names
class_names = ['no','yes']


# Load model


numerical = ['Age','BMI','AlcoholConsumption','PhysicalActivity','DietQuality',
             'SleepQuality','SystolicBP','DiastolicBP','CholesterolTotal',
             'CholesterolLDL','CholesterolHDL','CholesterolTriglycerides',
             'UPDRS','MoCA','FunctionalAssessment']


# Prediction function
def predict_image(file_path):
    img_height, img_width = 224,224  # Adjust these dimensions based on your model input
    my_image = load_img(file_path, target_size=(img_height, img_width))
    my_image = img_to_array(my_image)
    my_image = np.expand_dims(my_image, axis=0)

    # Predict
    out = np.round(model.predict(my_image)[0], 2)

    # Create a bar chart for visualization
    fig = plt.figure(figsize=(7, 4))
    plt.barh(class_names, out, color='lightgray', edgecolor='red', linewidth=1, height=0.5)

    for index, value in enumerate(out):
        plt.text(value / 2 + 0.1, index, f"{100 * value:.2f}%", fontweight='bold')

    plt.xticks([])
    plt.yticks(range(len(class_names)), labels=class_names, fontweight='bold', fontsize=14)
    chart_path = os.path.join("static", "pred_img.png")
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    print(out)

    return out, chart_path

UPLOAD_FOLDER = 'static/uploads/'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

app.secret_key = "secret key"


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/login")
def login():
    return render_template("login.html")


@app.route('/logon')
def logon():
    return render_template('signup.html')


@app.route("/signup", methods=["post", "get"])
def signup():
    username = request.form['user']
    name = request.form['name']
    email = request.form['email']
    number = request.form["mobile"]
    password = request.form['password']
    role = "student"
    con = sqlite3.connect('signup.db')
    cur = con.cursor()
    cur.execute("insert into `info` (`user`,`email`, `password`,`mobile`,`name`,'role') VALUES (?, ?, ?, ?, ?,?)",
                (username, email, password, number, name, role))
    con.commit()
    con.close()
    return render_template("index.html")


@app.route("/signin", methods=["POST"])
def signin():
    mail1 = request.form['user']
    password1 = request.form['password']

    # Connect to database
    con = sqlite3.connect('signup.db')
    cursor = con.cursor()

    # Query user
    cursor.execute("SELECT user, password, role FROM info WHERE user = ? AND password = ?", (mail1, password1))
    user_data = cursor.fetchone()

    # Admin login (hardcoded)
    if mail1 == 'admin' and password1 == 'admin':
        session['username'] = 'admin'
        session['role'] = 'admin'
        flash(('success', 'Logged in as Admin.'))
        return redirect('/myful')

    # User found in DB
    elif user_data:
        session['username'] = user_data[0]
        session['role'] = user_data[2]  # Save role (if needed later)
        flash(('success', f"Welcome, {user_data[0]}!"))
        return redirect('/myful')

    # Login failed
    else:
        flash(('danger', 'Invalid username or password. Please try again.'))
        return render_template("signup.html")


@app.route("/myful")
def myful():
    return render_template("student.html")



@app.route('/logout')
def home():
    session.pop('username', None)
    return render_template("index.html")



# Load the trained model once when the server starts
model = tf.keras.models.load_model('parkinsons_model_wave.h5')

@app.route('/check', methods=['GET', 'POST'])
def homecheck():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template("result.html", result="❌ No file uploaded.")

        file = request.files['file']
        if file.filename == '':
            return render_template("result.html", result="❌ No file selected.")

        file_path = os.path.join('uploads', file.filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(file_path)

        try:
            # Load and preprocess image
            img = image.load_img(file_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            # Load model
            model = tf.keras.models.load_model('parkinsons_model_wave.h5')

            # Predict
            prediction = model.predict(img_array)
            os.remove(file_path)

            result = "🧠 Parkinson's Detected" if prediction[0][0] > 0.5 else "✅ Healthy Drawing"
            return render_template("result.html", result=result)

        except Exception as e:
            return render_template("result.html", result=f"⚠️ Error: {str(e)}")

    return render_template("check.html")


def prediction(img):
    import numpy as np
    import matplotlib.pyplot as plt
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import load_img, img_to_array

    # Load your saved model
    model = load_model("resnet101_model.h5")

    # Set image size and class names
    img_height, img_width = 128,128  # adjust as per your model input
    class_names = ['NO', 'YES']  # replace with your actual class names
    my_image = load_img(img, target_size=(img_height, img_width))
    my_image = img_to_array(my_image)
    my_image = np.expand_dims(my_image, 0)

    out = np.round(model.predict(my_image)[0], 2)
    predicted_class = class_names[np.argmax(out)]
    return predicted_class

@app.route('/predicts', methods=['POST'])
def predicts():
    if 'file' not in request.files:
        return render_template('result1.html', result="❌ No file uploaded.")

    file = request.files['file']
    if file.filename == '':
        return render_template('result1.html', result="❌ No selected file.")

    if file:
        file_path = os.path.join('uploads', file.filename)
        os.makedirs('uploads', exist_ok=True)
        file.save(file_path)

        try:
    # Load and preprocess image
            
            predicted_class = prediction(file_path)
            print(predicted_class)
            # Interpret the result
            if predicted_class == 'YES':
                result = "Parkinson's Disease"
            else:
                result = "Healthy"

            # Render the result in result1.html
            return render_template('result1.html', result=result)

        except Exception as e:
            return f"An error occurred: {e}"

        except Exception as e:
            return render_template('result1.html', result=f'⚠️ Prediction failed: {str(e)}')

@app.route("/clinical")
def next():
    return render_template("cliincal.html")


@app.route("/predict", methods=["POST"])
def predict():

    model = joblib.load(r"../clinical data/model.pkl")
    scaler = joblib.load(r"../clinical data/scaler.pkl")
    columns = joblib.load(r"../clinical data/columns.pkl")

    data = dict(request.json)

    print(data)

    sample = pd.DataFrame([data])

    numerical = [
        'Age','BMI','AlcoholConsumption','PhysicalActivity',
        'DietQuality','SleepQuality','SystolicBP','DiastolicBP',
        'CholesterolTotal','CholesterolLDL','CholesterolHDL',
        'CholesterolTriglycerides','UPDRS','MoCA',
        'FunctionalAssessment'
    ]

    # Ensure correct column order
    sample = sample[columns]

    # Scale numerical columns
    sample[numerical] = scaler.transform(sample[numerical])

    # Prediction
    prediction = int(model.predict(sample)[0])

    # Probability
    prob = model.predict_proba(sample)[0]

    healthy_confidence = float(prob[0])
    parkinson_confidence = float(prob[1])

    print("Prediction:", prediction)
    print("Confidence:", prob)

    result = "🧠 Parkinson’s Detected" if prediction == 1 else "✅ Healthy"

    return jsonify({
        "prediction": prediction,
        "result": result,
        "healthy_confidence": round(healthy_confidence * 100, 2),
        "parkinson_confidence": round(parkinson_confidence * 100, 2)
    })
# 🎲 Random Fill API
@app.route("/random", methods=["GET"])
def random_sample():
    data = pd.read_csv("../clinical data/parkinsons_disease_data.csv")

    target = request.args.get("target")

    if target is not None:
        data = data[data['Diagnosis'] == int(target)]

    sample_full = data.sample(n=1)

    actual = int(sample_full['Diagnosis'].values[0])

    sample = sample_full.drop(['PatientID','DoctorInCharge','Diagnosis'], axis=1)

    return jsonify({
        "actual": actual,
        "data": sample.iloc[0].to_dict()
    })
@app.route("/full")
def full():
    return render_template("full.html")



# =====================================================
# 🧠 LOAD MODELS
# =====================================================

# ✍ DRAWING MODEL
wave_model = tf.keras.models.load_model(
    "parkinsons_model_wave.h5"
)

# 🖼 MRI MODEL
mri_model = load_model(
    "resnet101_model.h5"
)

# 📊 CLINICAL MODEL
clinical_model = joblib.load(
    r"../clinical data/model.pkl"
)

scaler = joblib.load(
    r"../clinical data/scaler.pkl"
)

columns = joblib.load(
    r"../clinical data/columns.pkl"
)

# =====================================================
# 📊 NUMERICAL COLUMNS
# =====================================================

numerical = [
        'Age','BMI','AlcoholConsumption','PhysicalActivity',
        'DietQuality','SleepQuality','SystolicBP','DiastolicBP',
        'CholesterolTotal','CholesterolLDL','CholesterolHDL',
        'CholesterolTriglycerides','UPDRS','MoCA',
        'FunctionalAssessment'
    ]

# =====================================================
# ✍ DRAWING PREDICTION
# =====================================================

def predict_drawing(file_path):

    img = image.load_img(

        file_path,

        target_size=(224, 224)

    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    prediction = wave_model.predict(
        img_array
    )

    if prediction[0][0] > 0.5:

        return "🧠 Parkinson's Detected"

    return "✅ Healthy Drawing"

# =====================================================
# 🖼 MRI PREDICTION
# =====================================================

def predict_mri(file_path):

    class_names = ['NO', 'YES']

    img_height = 128
    img_width = 128

    img = image.load_img(

        file_path,

        target_size=(img_height, img_width)

    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    prediction = mri_model.predict(
        img_array
    )[0]

    predicted_class = class_names[
        np.argmax(prediction)
    ]

    if predicted_class == "YES":

        return "🧠 Parkinson's Disease"

    return "✅ Healthy"



def predict_clinical(data):

    # =====================================================
    # 📦 DATAFRAME
    # =====================================================
    sample = pd.DataFrame([data])

    # =====================================================
    # ✅ KEEP ONLY TRAINED COLUMNS
    # =====================================================
    trained_columns = columns

    sample = sample.reindex(
        columns=trained_columns,
        fill_value=0
    )

    # =====================================================
    # 📊 NUMERICAL COLUMNS
    # =====================================================
    numerical_cols = [
        col for col in trained_columns
        if col in numerical
    ]

    # =====================================================
    # 📊 SCALE
    # =====================================================
    sample[numerical_cols] = scaler.transform(
        sample[numerical_cols]
    )

    # =====================================================
    # 🔮 PREDICT
    # =====================================================
    pred = int(clinical_model.predict(sample)[0])

    prob = clinical_model.predict_proba(sample)[0]

    healthy_confidence = round(float(prob[0]) * 100, 2)
    parkinson_confidence = round(float(prob[1]) * 100, 2)

    # =====================================================
    # 📢 RESULT
    # =====================================================
    result = (
        "🧠 Parkinson's Detected"
        if pred == 1
        else "✅ Healthy"
    )

    final_confidence = max(
        healthy_confidence,
        parkinson_confidence
    )

    return {
        "prediction": pred,
        "result": result,
        "confidence": final_confidence,
        "healthy_confidence": healthy_confidence,
        "parkinson_confidence": parkinson_confidence
    }

@app.route("/predict_all", methods=["POST"])
def predict_all():

    try:

        # =====================================================
        # 📦 GET CLINICAL DATA
        # =====================================================

        data = request.form.to_dict()

        # Convert numerical values safely
        for key in numerical:

            try:
                data[key] = float(data.get(key, 0))
            except:
                data[key] = 0

        # =====================================================
        # 📊 CLINICAL PREDICTION
        # =====================================================

        clinical_result = predict_clinical(data)

        # =====================================================
        # ✍ DRAWING PREDICTION
        # =====================================================

        drawing_result = "Not Uploaded"

        if "drawing_file" in request.files:

            drawing_file = request.files["drawing_file"]

            if drawing_file.filename.strip() != "":

                drawing_path = os.path.join(
                    UPLOAD_FOLDER,
                    drawing_file.filename
                )

                drawing_file.save(drawing_path)

                drawing_result = predict_drawing(
                    drawing_path
                )

        # =====================================================
        # 🖼 MRI PREDICTION
        # =====================================================

        mri_result = "Not Uploaded"

        if "mri_file" in request.files:

            mri_file = request.files["mri_file"]

            if mri_file.filename.strip() != "":

                mri_path = os.path.join(
                    UPLOAD_FOLDER,
                    mri_file.filename
                )

                mri_file.save(mri_path)

                mri_result = predict_mri(
                    mri_path
                )

        # =====================================================
        # 🧠 FINAL DECISION
        # =====================================================

        parkinson_count = 0

        # Clinical Result
        if clinical_result["prediction"] == 1:
            parkinson_count += 1

        # Drawing Result
        if "Parkinson" in drawing_result:
            parkinson_count += 1

        # MRI Result
        if "Parkinson" in mri_result:
            parkinson_count += 1

        # =====================================================
        # FINAL RESULT
        # =====================================================

        if parkinson_count >= 2:

            final_result = (
                "🧠 High Chance of Parkinson's Disease"
            )

        elif parkinson_count == 1:

            final_result = (
                "⚠ Moderate Risk of Parkinson's"
            )

        else:

            final_result = "✅ Healthy"

        # =====================================================
        # ✅ RESPONSE
        # =====================================================

        return jsonify({

            "status": "success",

            "clinical_prediction": {
                "prediction": int(
                    clinical_result["prediction"]
                ),
                "result": clinical_result["result"],
                "confidence": float(
                    clinical_result["confidence"]
                ),
                "healthy_confidence": float(
                    clinical_result["healthy_confidence"]
                ),
                "parkinson_confidence": float(
                    clinical_result["parkinson_confidence"]
                )
            },

            "drawing_prediction": drawing_result,

            "mri_prediction": mri_result,

            "final_prediction": final_result

        })

    except Exception as e:

        return jsonify({

            "status": "error",

            "message": str(e)

        })
if __name__ == '__main__':
    # Ensure folders exist
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("static", exist_ok=True)
    app.run()
