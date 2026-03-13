import cv2
import mediapipe as mp
import numpy as np
import math

# AI OCR
try:
    import easyocr
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


# -------------------- MediaPipe setup --------------------
mp_hands = mp.solutions.hands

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
smooth_palm_x, smooth_palm_y = 0, 0

draw_color = (255, 0, 0)   # default blue
brush_thickness = 8
eraser_thickness = 60

alpha = 0.18
max_jump = 40
min_draw_distance = 2

# Whiteboard toggle
whiteboard_mode = False

# Undo / Redo
undo_stack = []
redo_stack = []
frame_count = 0
last_action_time = 0
action_cooldown = 8

# OCR result
recognized_text = "Press T to convert writing to text"

# EasyOCR reader
reader = None
if OCR_AVAILABLE:
    reader = easyocr.Reader(['en'], gpu=False)


# -------------------- Helper functions --------------------
def save_canvas_state():
    global undo_stack, redo_stack, canvas
    if canvas is not None:
        undo_stack.append(canvas.copy())
        if len(undo_stack) > 20:
            undo_stack.pop(0)
        redo_stack.clear()


def finger_is_up(lm, tip_id, pip_id):
    return lm[tip_id].y < lm[pip_id].y


def only_index_up(hand_landmarks):
    lm = hand_landmarks.landmark
    index_up = finger_is_up(lm, 8, 6)
    middle_up = finger_is_up(lm, 12, 10)
    ring_up = finger_is_up(lm, 16, 14)
    pinky_up = finger_is_up(lm, 20, 18)
    return index_up and not middle_up and not ring_up and not pinky_up


def two_fingers_up(hand_landmarks):
    lm = hand_landmarks.landmark
    index_up = finger_is_up(lm, 8, 6)
    middle_up = finger_is_up(lm, 12, 10)
    ring_up = finger_is_up(lm, 16, 14)
    pinky_up = finger_is_up(lm, 20, 18)
    return index_up and middle_up and not ring_up and not pinky_up


def open_palm(hand_landmarks):
    lm = hand_landmarks.landmark
    index_up = finger_is_up(lm, 8, 6)
    middle_up = finger_is_up(lm, 12, 10)
    ring_up = finger_is_up(lm, 16, 14)
    pinky_up = finger_is_up(lm, 20, 18)

    fingers_up = sum([index_up, middle_up, ring_up, pinky_up])
    return fingers_up >= 3


def get_palm_center(lm, w, h):
    palm_x = int((lm[0].x + lm[5].x + lm[9].x + lm[13].x + lm[17].x) / 5 * w)
    palm_y = int((lm[0].y + lm[5].y + lm[9].y + lm[13].y + lm[17].y) / 5 * h)
    return palm_x, palm_y


def get_whiteboard_view(frame_shape, canvas):
    """
    Create a whiteboard image:
    white background + colored strokes from canvas
    """
    board = np.ones(frame_shape, dtype=np.uint8) * 255

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    board[mask] = canvas[mask]

    return board


def preprocess_for_ocr(canvas, frame_shape):
    """
    Convert drawing into a cleaner black-text-on-white image for OCR
    """
    board = get_whiteboard_view(frame_shape, canvas)

    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)

    # Strong threshold to make writing clearer
    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY_INV)

    # Slightly thicken strokes for OCR
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    return board, thresh


def recognize_text_from_canvas(canvas, frame_shape):
    if not OCR_AVAILABLE:
        return "easyocr is not installed. Run: pip install easyocr"

    board, thresh = preprocess_for_ocr(canvas, frame_shape)

    # Crop only written area
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return "No writing detected."

    x, y, w, h = cv2.boundingRect(coords)

    pad = 20
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(board.shape[1], x + w + pad)
    y2 = min(board.shape[0], y + h + pad)

    roi = board[y1:y2, x1:x2]

    results = reader.readtext(roi, detail=0, paragraph=True)

    if not results:
        return "Could not recognize text."

    text = " ".join(results).strip()
    return text if text else "Could not recognize text."


def draw_toolbar(img, h):
    # Toolbar
    cv2.rectangle(img, (10, 10), (110, 60), (255, 0, 0), -1)
    cv2.putText(img, "BLUE", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(img, (120, 10), (220, 60), (0, 255, 0), -1)
    cv2.putText(img, "GREEN", (130, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(img, (230, 10), (330, 60), (0, 0, 255), -1)
    cv2.putText(img, "RED", (260, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(img, (340, 10), (440, 60), (0, 0, 0), -1)
    cv2.putText(img, "ERASE", (350, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.rectangle(img, (450, 10), (560, 60), (0, 255, 255), -1)
    cv2.putText(img, "CLEAR", (470, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    mode_text = "WHITEBOARD" if whiteboard_mode else "CAMERA MODE"
    cv2.putText(img, mode_text, (590, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255) if not whiteboard_mode else (0, 0, 0), 2)

    cv2.putText(img, f"Thickness: {brush_thickness}", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255) if not whiteboard_mode else (0, 0, 0), 2)

    cv2.putText(img, "1 finger=Draw | 2 fingers=Pause | 3+ fingers=Erase", (10, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255) if not whiteboard_mode else (0, 0, 0), 2)

    cv2.putText(img, "W=Whiteboard | T=Text | U=Undo | R=Redo | C=Clear | ESC=Exit", (10, h - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255) if not whiteboard_mode else (0, 0, 0), 2)


# -------------------- Main window --------------------
cv2.namedWindow("Air Drawing", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Air Drawing", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    frame_count += 1

    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Base display
    if whiteboard_mode:
        display = get_whiteboard_view(frame.shape, canvas)
    else:
        display = frame.copy()

    # Draw toolbar
    draw_toolbar(display, h)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # Index finger point
            x1 = int(lm[8].x * w)
            y1 = int(lm[8].y * h)

            # Palm center
            palm_x, palm_y = get_palm_center(lm, w, h)

            # Smooth index
            if smooth_x == 0 and smooth_y == 0:
                smooth_x, smooth_y = x1, y1
            else:
                smooth_x = int(alpha * x1 + (1 - alpha) * smooth_x)
                smooth_y = int(alpha * y1 + (1 - alpha) * smooth_y)

            # Smooth palm
            if smooth_palm_x == 0 and smooth_palm_y == 0:
                smooth_palm_x, smooth_palm_y = palm_x, palm_y
            else:
                smooth_palm_x = int(alpha * palm_x + (1 - alpha) * smooth_palm_x)
                smooth_palm_y = int(alpha * palm_y + (1 - alpha) * smooth_palm_y)

            # Pointer
            cv2.circle(display, (smooth_x, smooth_y), 8, (0, 255, 255), -1)

            # ---------------- Toolbar selection ----------------
            if smooth_y < 60:
                prev_x, prev_y = 0, 0

                if 10 < smooth_x < 110:
                    draw_color = (255, 0, 0)

                elif 120 < smooth_x < 220:
                    draw_color = (0, 255, 0)

                elif 230 < smooth_x < 330:
                    draw_color = (0, 0, 255)

                elif 340 < smooth_x < 440:
                    draw_color = (0, 0, 0)

                elif 450 < smooth_x < 560:
                    save_canvas_state()
                    canvas = np.zeros_like(frame)

            # ---------------- Draw mode ----------------
            elif only_index_up(hand_landmarks):
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = smooth_x, smooth_y
                    if frame_count - last_action_time > action_cooldown:
                        save_canvas_state()
                        last_action_time = frame_count

                distance = math.hypot(smooth_x - prev_x, smooth_y - prev_y)

                if distance < max_jump:
                    cv2.line(canvas, (prev_x, prev_y), (smooth_x, smooth_y),
                             draw_color, brush_thickness)

                prev_x, prev_y = smooth_x, smooth_y

            # ---------------- Pause mode ----------------
            elif two_fingers_up(hand_landmarks):
                prev_x, prev_y = 0, 0

            # ---------------- Erase mode ----------------
            elif open_palm(hand_landmarks):
                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = smooth_palm_x, smooth_palm_y
                    if frame_count - last_action_time > action_cooldown:
                        save_canvas_state()
                        last_action_time = frame_count

                distance = math.hypot(smooth_palm_x - prev_x, smooth_palm_y - prev_y)

                if distance < max_jump * 2:
                    # erase by drawing black on canvas
                    cv2.line(canvas, (prev_x, prev_y), (smooth_palm_x, smooth_palm_y),
                             (0, 0, 0), eraser_thickness)

                prev_x, prev_y = smooth_palm_x, smooth_palm_y

            else:
                prev_x, prev_y = 0, 0

    # Final output
    if whiteboard_mode:
        output = get_whiteboard_view(frame.shape, canvas)
        draw_toolbar(output, h)
        cv2.circle(output, (smooth_x, smooth_y), 8, (0, 255, 255), -1)
    else:
        gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        cam = cv2.bitwise_and(frame, mask)
        output = cv2.bitwise_or(cam, canvas)

        draw_toolbar(output, h)
        cv2.circle(output, (smooth_x, smooth_y), 8, (0, 255, 255), -1)

    cv2.imshow("Air Drawing", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('+') or key == ord('='):
        brush_thickness += 2

    elif key == ord('-') or key == ord('_'):
        brush_thickness = max(1, brush_thickness - 2)

    elif key == ord('c'):
        save_canvas_state()
        canvas = np.zeros_like(frame)

    elif key == ord('u'):
        if undo_stack:
            redo_stack.append(canvas.copy())
            canvas = undo_stack.pop()

    elif key == ord('r'):
        if redo_stack:
            undo_stack.append(canvas.copy())
            canvas = redo_stack.pop()

    elif key == ord('w'):
        whiteboard_mode = not whiteboard_mode

    elif key == ord('t'):
        recognized_text = recognize_text_from_canvas(canvas, frame.shape)

        # Show OCR preview
        preview_board, preview_thresh = preprocess_for_ocr(canvas, frame.shape)
        cv2.imshow("OCR Preprocessed", preview_thresh)

        text_window = np.ones((250, 900, 3), dtype=np.uint8) * 255
        cv2.putText(text_window, "Recognized Text:", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

        lines = []
        words = recognized_text.split()
        line = ""
        for word in words:
            test_line = line + word + " "
            if len(test_line) < 60:
                line = test_line
            else:
                lines.append(line)
                line = word + " "
        lines.append(line)

        y = 90
        for ln in lines:
            cv2.putText(text_window, ln.strip(), (20, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            y += 40

        cv2.imshow("Recognized Text", text_window)
        print("Recognized Text:", recognized_text)

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
