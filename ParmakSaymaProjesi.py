import cv2
import time
import os
import ElTakip as htm

wCam, hCam = 640, 480

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

folderPath = "eller"
myList = os.listdir(folderPath)

overlayList = [cv2.imread(f'{folderPath}/{imPath}') for imPath in myList]

detector = htm.HandDetector(detection_confidence=0.75)
pTime = 0

tipIds = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    img = detector.find_hands(img)
    lmList = detector.find_position(img, draw=False)
    # print(lmList)

    if lmList:
        parmaklar = []

        parmaklar.append(1 if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1] else 0)

        for id in range(1, 5):
            parmaklar.append(1 if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2] else 0)

        # print(parmaklar)
        toplamParmaklar = parmaklar.count(1)
        print(toplamParmaklar)

        h, w, c = overlayList[toplamParmaklar - 1].shape
        img[0:h, 0:w] = overlayList[toplamParmaklar - 1]

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (400, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
