import face_recognition
import cv2
import os
import tkinter as tk
from tkinter import filedialog
import numpy as np

# --- Helper: Check if two faces are duplicates ---
def is_duplicate(face, face_list, tol=20):
    """Check if a face location is already in the list (within tolerance)."""
    (top, right, bottom, left) = face
    for (t, r, b, l) in face_list:
        if abs(top - t) < tol and abs(right - r) < tol and abs(bottom - b) < tol and abs(left - l) < tol:
            return True
    return False

# --- 1. Load Known Faces ---
print("Loading known faces from the 'database' folder...")
known_face_encodings = []
known_face_names = []
directory_path = 'database/'

if not os.path.isdir(directory_path):
    print(f"Error: The directory '{directory_path}' was not found.")
    exit()

for filename in os.listdir(directory_path):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(directory_path, filename)
        person_image = face_recognition.load_image_file(image_path)
        try:
            face_encoding = face_recognition.face_encodings(person_image)[0]
            known_face_encodings.append(face_encoding)
            person_name = os.path.splitext(filename)[0]
            known_face_names.append(person_name)
            print(f" -> Loaded '{person_name}'")
        except IndexError:
            print(f"Warning: No face found in {filename}. Skipping.")

if not known_face_encodings:
    print("No faces were loaded. Exiting.")
    exit()

print("\nDatabase loading complete.")

# --- 2. Select Target Image ---
root = tk.Tk()
root.withdraw()
print("Select the image you want to analyze.")
target_image_path = filedialog.askopenfilename(title="Select an image to recognize faces in")

if not target_image_path:
    print("No target image selected. Exiting.")
    exit()

target_image = cv2.imread(target_image_path)
rgb_target_image = cv2.cvtColor(target_image, cv2.COLOR_BGR2RGB)

# --- 3. Find Faces ---
print("\nFinding and recognizing faces...")

cnn_faces = face_recognition.face_locations(rgb_target_image, model="cnn")
hog_faces = face_recognition.face_locations(rgb_target_image, model="hog")

all_face_locations = cnn_faces.copy()
for hog_face in hog_faces:
    if not is_duplicate(hog_face, all_face_locations):
        all_face_locations.append(hog_face)

face_encodings = face_recognition.face_encodings(rgb_target_image, all_face_locations)

count = 0
threshold = 0.65

for (top, right, bottom, left), face_encoding in zip(all_face_locations, face_encodings):
    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
    best_match_index = np.argmin(face_distances)
    best_distance = face_distances[best_match_index]

    if best_distance < threshold:
        name = known_face_names[best_match_index]
        count += 1
    else:
        name = "Unknown"

    # Draw box + label
    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
    cv2.rectangle(target_image, (left, top), (right, bottom), color, 2)

    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.6
    thickness = 1
    text_size, _ = cv2.getTextSize(name, font, font_scale, thickness)

    cv2.rectangle(
        target_image,
        (left, top - text_size[1] - 10),
        (left + text_size[0] + 12, top),
        color,
        cv2.FILLED,
    )
    cv2.putText(
        target_image,
        name,
        (left + 6, top - 6),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
    )

# --- 4. Save + Show ---
print("\n--- Recognition Report ---")
if count == 0:
    print("No known faces recognized.")
elif count == 1:
    print("1 known face recognized.")
else:
    print(f"{count} known faces recognized.")
print("--------------------------")

cv2.imwrite("result.jpg", target_image)
print("Output saved as 'result.jpg'.")

cv2.imshow('Face Recognition Result', target_image)
print("Press any key to close the window.")
cv2.waitKey(0)
cv2.destroyAllWindows()
