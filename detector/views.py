# from django.shortcuts import render
# from django.core.files.storage import FileSystemStorage
# import cv2
# import numpy as np

# def home(request):
#     # This context will be used to pass data to the template
#     context = {}
#     if request.method == 'POST' and request.FILES.get('image'):
#         # Get the uploaded image from the form
#         uploaded_file = request.FILES['image']
#         fs = FileSystemStorage()
        
#         # Save the uploaded image to a temporary location
#         filename = fs.save(uploaded_file.name, uploaded_file)
#         uploaded_image_url = fs.url(filename)
        
#         # --- Human Detection Logic ---
#         # Get the full path to the image
#         image_path = fs.path(filename)
        
#         # Read the image using OpenCV
#         image_to_process = cv2.imread(image_path)

#         # Initialize the HOG descriptor/person detector 
#         hog = cv2.HOGDescriptor()
#         hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

#         # Detect people in the image
#         # winStride and padding can be adjusted for better detection
#         (rects, weights) = hog.detectMultiScale(image_to_process, winStride=(4, 4), padding=(8, 8), scale=1.05)
        
#         # Draw bounding boxes for each detected person
#         for (x, y, w, h) in rects:
#             cv2.rectangle(image_to_process, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
#         # The number of people counted is the number of rectangles [cite: 10]
#         human_count = len(rects)

#         # --- Save the processed image ---
#         processed_filename = 'processed_' + filename
#         processed_image_path = fs.path(processed_filename)
#         cv2.imwrite(processed_image_path, image_to_process)
#         processed_image_url = fs.url(processed_filename)

#         # Add data to the context to display on the webpage
#         context['original_image'] = uploaded_image_url
#         context['processed_image'] = processed_image_url
#         context['human_count'] = human_count
#         context['filename'] = filename

#         # Optional: Clean up the original uploaded file
#         # fs.delete(filename)

#     return render(request, 'detector/home.html', context)

from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import cv2
import numpy as np
import os
from django.conf import settings

def home(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('image'):
        uploaded_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(uploaded_file.name, uploaded_file)
        uploaded_image_url = fs.url(filename)
        
        # --- Human Detection Logic with YOLO ---
        image_path = fs.path(filename)
        image_to_process = cv2.imread(image_path)
        
        # Get image dimensions
        (H, W) = image_to_process.shape[:2]

        # --- Load YOLO Model ---
        # Define paths to YOLO files
        yolo_path = os.path.join(settings.BASE_DIR, 'yolo_model')
        weights_path = os.path.join(yolo_path, 'yolov3.weights')
        config_path = os.path.join(yolo_path, 'yolov3.cfg')
        names_path = os.path.join(yolo_path, 'coco.names')

        # Load class names
        with open(names_path, 'r') as f:
            LABELS = f.read().strip().split('\n')
            
        # Load the network
        net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
        
        # Get the output layer names
        ln = net.getLayerNames()
        output_layers = [ln[i - 1] for i in net.getUnconnectedOutLayers()]
        
        # --- Preprocess Image and Run Detection ---
        # Create a blob from the image
        blob = cv2.dnn.blobFromImage(image_to_process, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        layer_outputs = net.forward(output_layers)
        
        # --- Process Detections ---
        boxes = []
        confidences = []
        class_ids = []

        for output in layer_outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                # We are only interested in the 'person' class, which has index 0 in COCO
                if class_id == 0 and confidence > 0.5: # Confidence threshold
                    # Scale bounding box coordinates
                    box = detection[0:4] * np.array([W, H, W, H])
                    (centerX, centerY, width, height) = box.astype("int")
                    
                    # Use the center (x, y)-coordinates to derive the top and left corner
                    x = int(centerX - (width / 2))
                    y = int(centerY - (height / 2))
                    
                    boxes.append([x, y, int(width), int(height)])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
                    
        # Apply non-maxima suppression to remove overlapping boxes
        idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        human_count = 0
        if len(idxs) > 0:
            for i in idxs.flatten():
                # Check if the detected object is a person
                if class_ids[i] == 0:
                    human_count += 1
                    (x, y) = (boxes[i][0], boxes[i][1])
                    (w, h) = (boxes[i][2], boxes[i][3])
                    cv2.rectangle(image_to_process, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
        # --- Save and display results ---
        processed_filename = 'processed_' + filename
        processed_image_path = fs.path(processed_filename)
        cv2.imwrite(processed_image_path, image_to_process)
        processed_image_url = fs.url(processed_filename)

        context['original_image'] = uploaded_image_url
        context['processed_image'] = processed_image_url
        context['human_count'] = human_count
        context['filename'] = filename

    return render(request, 'detector/home.html', context)