import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

path = 'training_images'
images = []
classNames = []
myList = os.listdir(path)
print(f"Found training images: {myList}")

for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    images.append(curImg)
    classNames.append(os.path.splitext(cl)[0])
print(f"Names extracted: {classNames}")


def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList


def markAttendance(name):
    with open('Attendance.csv', 'a+') as f:
        myDataList = f.readlines()
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
            
        # BUG FIX: This 'if' statement used to be inside the loop, 
        # causing duplicate entries. It is now correctly placed outside!
        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dtString}')


encodeListKnown = findEncodings(images)
print('Encoding Complete')

# --- Video Setup ---
video_path = 'OMSOM_30.mp4' 
cap = cv2.VideoCapture(video_path)

print('Starting Video Processing...')

while True:
    success, img = cap.read()
    
    # If the video ends or cannot be read, break the loop
    if not success:
        print("Video ended or file not found.")
        break

    # Resize to 50% for faster processing (without making it too blurry)
    imgS = cv2.resize(img, (0, 0), None, 0.5, 0.5)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        
        matchIndex = np.argmin(faceDis)

        # Scale the face locations back up by 2 (since we shrank by 0.5)
        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2

        if matches[matchIndex]:
            # KNOWN FACE: Draw Green Box
            name = classNames[matchIndex].upper()
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)
        else:
            # UNKNOWN FACE: Draw Red Box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 0, 255), cv2.FILLED)
            cv2.putText(img, "UNKNOWN", (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            
    # Display the output
    cv2.imshow('Video Face Recognition', img)
    
    # Wait 1 millisecond between frames, and allow quitting by pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources when done
cap.release()
cv2.destroyAllWindows()