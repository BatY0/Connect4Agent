import cv2
import numpy as np

# STANDARD RGB COLORS (Used for Model Vision)
RGB_COLORS = {
    'bg': (0, 0, 255),  # Pure Blue Board
    'p1': (255, 0, 0),  # Pure Red (Player 1)
    'p2': (255, 255, 0),  # Pure Yellow (Player 2)
    'empty': (200, 200, 200)  # Light Grey Slots
}


def render_board(board_array, size=(224, 224)):
    """
    Renders a 7x6 board state in RGB format.
    Returns an RGB image (Numpy array).
    """
    # Create background (Blue)
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:] = RGB_COLORS['bg']

    col_w = size[0] // 7
    row_h = size[1] // 6
    radius = int(min(col_w, row_h) * 0.4)

    for col in range(7):
        for row in range(6):
            # Coordinates (Connect 4 engine: row 0 is bottom)
            # OpenCV coordinates: (0,0) is top-left
            center = (col * col_w + col_w // 2, (5 - row) * row_h + row_h // 2)
            val = board_array[col, row]

            color = RGB_COLORS['empty']
            if val == 1:
                color = RGB_COLORS['p1']
            elif val == 2:
                color = RGB_COLORS['p2']

            # Draw the slot
            cv2.circle(img, center, radius, color, -1)
            # Subtle black outline for clarity
            cv2.circle(img, center, radius, (0, 0, 0), 1)

    return img