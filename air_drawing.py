import cv2
import mediapipe as mp
import numpy as np
import math

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

canvas = None
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0

draw_color = (255,0,0)
brush_thickness = 8
eraser_thickness = 35

alpha = 0.35
max_jump = 60


def finger_is_up(lm, tip_id, pip_id):
    return lm[tip_id].y < lm[pip_id].y


def only_index_up(hand_landmarks):
    lm = hand_landmarks.landmark

    index_up = finger_is_up(lm,8,6)
    middle_up = finger_is_up(lm,12,10)
    ring_up = finger_is_up(lm,16,14)
    pinky_up = finger_is_up(lm,20,18)

    return index_up and not middle_up and not ring_up and not pinky_up


cv2.namedWindow("Air Drawing", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Air Drawing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:

    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame,1)
    h,w,c = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Toolbar
    cv2.rectangle(frame,(10,10),(110,60),(255,0,0),-1)
    cv2.putText(frame,"BLUE",(20,45),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.rectangle(frame,(120,10),(220,60),(0,255,0),-1)
    cv2.putText(frame,"GREEN",(130,45),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.rectangle(frame,(230,10),(330,60),(0,0,255),-1)
    cv2.putText(frame,"RED",(260,45),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.rectangle(frame,(340,10),(440,60),(0,0,0),-1)
    cv2.putText(frame,"ERASE",(350,45),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    cv2.rectangle(frame,(450,10),(560,60),(0,255,255),-1)
    cv2.putText(frame,"CLEAR",(470,45),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)

    cv2.putText(frame,f"Thickness: {brush_thickness}",(10,h-20),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark

            x1 = int(lm[8].x * w)
            y1 = int(lm[8].y * h)

            if smooth_x == 0 and smooth_y == 0:
                smooth_x, smooth_y = x1, y1
            else:
                smooth_x = int(alpha*x1 + (1-alpha)*smooth_x)
                smooth_y = int(alpha*y1 + (1-alpha)*smooth_y)

            cv2.circle(frame,(smooth_x,smooth_y),8,(0,255,255),-1)

            if smooth_y < 60:

                prev_x, prev_y = 0,0

                if 10 < smooth_x < 110:
                    draw_color = (255,0,0)

                elif 120 < smooth_x < 220:
                    draw_color = (0,255,0)

                elif 230 < smooth_x < 330:
                    draw_color = (0,0,255)

                elif 340 < smooth_x < 440:
                    draw_color = (0,0,0)

                elif 450 < smooth_x < 560:
                    canvas = np.zeros_like(frame)

            elif only_index_up(hand_landmarks):

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = smooth_x, smooth_y

                distance = math.hypot(smooth_x-prev_x, smooth_y-prev_y)

                if distance < max_jump:

                    thickness = eraser_thickness if draw_color==(0,0,0) else brush_thickness

                    cv2.line(canvas,(prev_x,prev_y),(smooth_x,smooth_y),
                             draw_color,thickness)

                prev_x, prev_y = smooth_x, smooth_y

            else:
                prev_x, prev_y = 0,0


    gray_canvas = cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY)
    _,mask = cv2.threshold(gray_canvas,20,255,cv2.THRESH_BINARY_INV)
    mask = cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame,mask)
    output = cv2.bitwise_or(frame,canvas)

    cv2.imshow("Air Drawing",output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('+') or key == ord('='):
        brush_thickness += 2

    if key == ord('-') or key == ord('_'):
        brush_thickness = max(1,brush_thickness-2)

    if key == ord('c'):
        canvas = np.zeros_like(frame)

    if key == 27:
        break


cap.release()
cv2.destroyAllWindows()
