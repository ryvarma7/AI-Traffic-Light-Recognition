import cv2
import numpy as np

colors = {
    "red":    [((0,100,80),(10,255,255)), ((170,100,80),(180,255,255))],
    "yellow": [((15,80,80),(40,255,255))],
    "green":  [((40,50,50),(95,255,255))]
}

def clean_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask

cap = cv2.VideoCapture(0)
running = True  # Flag to control capturing

while True:
    if running:
        ret, frame = cap.read()
        if not ret:
            break
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        for cname in ["red","yellow","green"]:
            mask = np.zeros(hsv.shape[:2], dtype="uint8")
            for lo,hi in colors[cname]:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = clean_mask(mask)

            cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) > 200:
                    (x,y),r = cv2.minEnclosingCircle(c)
                    if r > 5:
                        cv2.circle(frame,(int(x),int(y)),int(r),(0,255,255),2)
                        cv2.putText(frame,cname.upper(),(int(x)-15,int(y)-15),
                                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        cv2.imshow("Accurate Traffic Light Detector", frame)
    else:
        # When paused, show a black screen with info
        blank = np.zeros((480,640,3), dtype=np.uint8)
        cv2.putText(blank, "PAUSED - Press 'r' to Resume", (50,240),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)
        cv2.imshow("Accurate Traffic Light Detector", blank)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Quit program
        break
    elif key == ord('s'):  # Stop/pause
        running = False
    elif key == ord('r'):  # Resume/start
        running = True

cap.release()
cv2.destroyAllWindows()
