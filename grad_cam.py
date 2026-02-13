import numpy as np
import cv2
from tensorflow.keras.preprocessing import image
from PIL import Image
from matplotlib import cm

def generate_grad_cam(model, img_array, last_conv_layer_name):
    """
    Generate a Grad-CAM heatmap for the given model and image.
    """
    grad_model = models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, np.argmax(predictions)]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., np.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0) / np.max(heatmap)
    return heatmap

def overlay_grad_cam(img_path, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image and save it.
    """
    img = image.load_img(img_path)
    img = image.img_to_array(img)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    heatmap = np.uint8(255 * heatmap)
    heatmap = cm.jet(heatmap)[:, :, :3]

    superimposed_img = heatmap * alpha + img
    superimposed_img = np.uint8(superimposed_img)

    modified_image_path = img_path.replace('static/', 'static/gradcam_')
    superimposed_img = Image.fromarray(superimposed_img.astype('uint8'))
    superimposed_img.save(modified_image_path)
    
    return modified_image_path

def detect_contours(img_path):
    """
    Detect contours in the image and draw red bounding boxes around them.
    """
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
    
    bounding_box_image_path = img_path.replace('static/', 'static/bounding_boxes_')
    cv2.imwrite(bounding_box_image_path, img)
    
    return bounding_box_image_path

def preprocess_image(img_path):
    """
    Preprocess the uploaded image for model prediction.
    """
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

def predict_disease_with_contours(model, img_array, img_path):
    """
    Predict the disease and get the image with bounding boxes.
    """
    prediction = model.predict(img_array)
    predicted_class = classes[np.argmax(prediction)]

    bounding_box_image_path = detect_contours(img_path)

    return predicted_class, bounding_box_image_path
