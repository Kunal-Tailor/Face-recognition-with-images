import face_recognition
import cv2
import os
import numpy as np

# --- 1. Configuration ---
DATABASE_FOLDER = 'database/'
TARGET_IMAGE_PATH = 'images/actors.jpeg'
OUTPUT_FILENAME = 'result_actors.jpg'

# --- Helper: Check if two faces are duplicates ---
def is_duplicate(face, face_list, tol=20):
    """Check if a face location is already in the list (within tolerance)."""
    (top, right, bottom, left) = face
    for (t, r, b, l) in face_list:
        if abs(top - t) < tol and abs(right - r) < tol and abs(bottom - b) < tol and abs(left - l) < tol:
            return True
    return False

# --- 2. Load Known Faces from the 'database' Folder ---
print(f"Loading known faces from '{DATABASE_FOLDER}'...")
known_face_encodings = []
known_face_names = []

if not os.path.isdir(DATABASE_FOLDER):
    print(f"Error: The directory '{DATABASE_FOLDER}' was not found.")
    exit()

for filename in os.listdir(DATABASE_FOLDER):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(DATABASE_FOLDER, filename)
        person_image = face_recognition.load_image_file(image_path)
        
        try:
            face_encoding = face_recognition.face_encodings(person_image, num_jitters=10)[0]
            known_face_encodings.append(face_encoding)
            person_name = os.path.splitext(filename)[0]
            known_face_names.append(person_name)
            print(f" -> Loaded '{person_name}'")
        except IndexError:
            print(f"Warning: No face found in {filename}. Skipping this file.")

if not known_face_encodings:
    print("No faces were loaded from the database. Exiting.")
    exit()

print("\nDatabase loading complete.")

# --- 3. Load the Target Image ---
if not os.path.exists(TARGET_IMAGE_PATH):
    print(f"Error: The target image '{TARGET_IMAGE_PATH}' was not found.")
    exit()

target_image = cv2.imread(TARGET_IMAGE_PATH)
rgb_target_image = cv2.cvtColor(target_image, cv2.COLOR_BGR2RGB)

# --- 4. Find and Recognize All Faces ---
print(f"\nFinding and recognizing faces in '{TARGET_IMAGE_PATH}'...")

# Detect with CNN
cnn_faces = face_recognition.face_locations(rgb_target_image, model="cnn")

# Detect with HOG (for missed side profiles)
hog_faces = face_recognition.face_locations(rgb_target_image, model="hog")

# Merge CNN + HOG results, removing duplicates
all_face_locations = cnn_faces.copy()
for hog_face in hog_faces:
    if not is_duplicate(hog_face, all_face_locations):
        all_face_locations.append(hog_face)

# Encode faces
face_encodings = face_recognition.face_encodings(rgb_target_image, all_face_locations, num_jitters=5)

count = 0
threshold = 0.65  # relaxed threshold

for (top, right, bottom, left), face_encoding in zip(all_face_locations, face_encodings):
    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
    best_match_index = np.argmin(face_distances)
    best_distance = face_distances[best_match_index]

    if best_distance < threshold:
        name = known_face_names[best_match_index]
        count += 1
    else:
        name = "Unknown"

    # Draw rectangle
    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
    cv2.rectangle(target_image, (left, top), (right, bottom), color, 2)

    # Label above the face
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

# --- 5. Save and Show ---
print(f"\n--- Recognition Report: {count} known face(s) found ---")
cv2.imwrite(OUTPUT_FILENAME, target_image)
print(f"Output image saved as '{OUTPUT_FILENAME}'.")
cv2.imshow('Face Recognition Result', target_image)
print("Press any key to close the window.")
cv2.waitKey(0)
cv2.destroyAllWindows()
