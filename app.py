import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

app = Flask(__name__)

model = load_model('models/rice_disease_classifier.h5')  
classes = ['Bacterial Blight', 'Brown Spot', 'Leaf Smut']

precision = 0.0
recall = 0.0
f1 = 0.0
accuracy = 0.0

metrics_calculated = False

def detect_contours(img_path):
    img = cv2.imread(img_path)
    hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_disease = np.array([20, 50, 50], dtype="uint8")
    upper_disease = np.array([40, 255, 255], dtype="uint8")

    mask = cv2.inRange(hsv_img, lower_disease, upper_disease)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        if cv2.contourArea(contour) > 500:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

    bounding_box_image_path = img_path.replace('static/', 'static/bounding_boxes_')
    cv2.imwrite(bounding_box_image_path, img)
    return bounding_box_image_path

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

def calculate_metrics(y_true, y_pred):
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    accuracy = accuracy_score(y_true, y_pred)
    return precision, recall, f1, accuracy

def plot_metrics(precision, recall, f1, accuracy):
    metrics = ['Precision', 'Recall', 'F1 Score', 'Accuracy']
    values = [precision, recall, f1, accuracy]
    
    plt.figure(figsize=(8, 6))
    plt.bar(metrics, values, color=['blue', 'green', 'red', 'purple'])
    plt.ylim([0, 1])
    plt.title("Model Performance Metrics")
    plt.ylabel("Value")

    graph_path = os.path.join('static', 'metrics_plot.png')
    plt.savefig(graph_path)
    plt.close() 
    return graph_path

def calculate_and_store_metrics():
    global precision, recall, f1, accuracy, metrics_calculated
    if not metrics_calculated:
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            'data/test',  
            target_size=(224, 224),
            batch_size=32, 
            class_mode='categorical'
        )
        y_true = test_generator.classes
        predictions = model.predict(test_generator)
        y_pred = np.argmax(predictions, axis=1) 
        precision, recall, f1, accuracy = calculate_metrics(y_true, y_pred)
        metrics_calculated = True
        print("Metrics calculated successfully!")

@app.route('/', methods=['GET', 'POST'])
def index():
    global precision, recall, f1, accuracy, metrics_calculated

    if not metrics_calculated:
        calculate_and_store_metrics()

    if request.method == 'POST':
        file = request.files['file']
        if file:
            file_path = os.path.join('static', file.filename)
            file.save(file_path)

            img_array = preprocess_image(file_path)
            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction)

            metrics_graph_path = plot_metrics(precision, recall, f1, accuracy)
            bounding_box_image_path = detect_contours(file_path)

            return render_template(
                'index.html', 
                prediction=classes[predicted_class], 
                image=os.path.basename(bounding_box_image_path),
                precision=precision,
                recall=recall,
                f1=f1,
                accuracy=accuracy,
                graph=os.path.basename(metrics_graph_path)
            )

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)