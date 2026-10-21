import numpy as np
import cv2

# Crop regions as fractions of the card (x0, y0, x1, y1), tuned on the 367x512 card scans.
# Name + version sit in the banner just below the art (left-aligned on characters,
# centered on actions/items, so the box spans the full width); the collector id
# ("10/204 • EN • 1") is printed in the bottom-left corner.
NAME_BOX = (0.02, 0.535, 0.98, 0.635)
ID_BOX = (0.0, 0.945, 0.30, 1.0)
# Location cards are printed sideways; once upright (landscape) the name is centered
# between the two stat shields and the id is bottom-left again.
LOCATION_NAME_BOX = (0.13, 0.50, 0.87, 0.635)
LOCATION_ID_BOX = (0.0, 0.89, 0.27, 0.985)

class ImageProcessor:
    def __order_points(self, pts):
        rect = np.zeros((4, 2), dtype="float32")

        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)

        rect[0] = pts[np.argmin(s)]      # TL
        rect[2] = pts[np.argmax(s)]      # BR
        rect[1] = pts[np.argmin(diff)]   # TR
        rect[3] = pts[np.argmax(diff)]   # BL

        return rect

    def __fix_warp(self, image, cards, width=630, height=880):
        warped_cards = []

        for card, x, y in cards:
            rect = self.__order_points(card)
            (tl, tr, br, bl) = rect

            bottom_width = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            top_width = np.sqrt( ((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            max_width = max(int(bottom_width), int(top_width))

            right_height = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) **2)) 
            left_height = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) **2))
            max_height = max(int(right_height), int(left_height)) 

            dest = np.array([
                [0, 0],
                [max_width - 1, 0],
                [max_width - 1, max_height - 1],
                [0, max_height - 1]
            ], dtype="float32")

            matrix = cv2.getPerspectiveTransform(rect, dest)
            warped_card = cv2.warpPerspective(image, matrix, (max_width, max_height))

            if max_width > max_height:
                center = (max_height / 2, max_height / 2)
                rotate = cv2.getRotationMatrix2D(center, 270, 1.0)
                warped_card = cv2. warpAffine(warped_card, rotate, (max_height, max_width))

            warped_cards.append((warped_card, x, y))

        return warped_cards

    def edge_detection(self, image_array, detect_width=None):
        # Finding cards doesn't need full resolution, but reading them does: with detect_width
        # the search runs on a copy that wide (and the returned step images are that size),
        # while cards are still warped out of the full-resolution image for OCR.
        full = image_array
        scale = 1.0
        if detect_width and image_array.shape[1] > detect_width:
            scale = detect_width / image_array.shape[1]
            image_array = cv2.resize(image_array, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        img = image_array.copy()
        img_contours = image_array.copy()
        img_bounds = image_array.copy()
        
        # Normalize Lighting (CLAHE)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))
        img_normalized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Gaussian Blur
        img_blurred = cv2.GaussianBlur(img_normalized, (5, 5), 0)

        # Grayscale
        img_gray = cv2.cvtColor(img_blurred, cv2.COLOR_BGR2GRAY)
        
        # Canny Edge Detection
        img_edges = cv2.Canny(img_gray, 40, 120)
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(img_edges, kernel, iterations=1)
        img_eroded = cv2.erode(dilated, kernel, iterations=1)

        # Find all contours, not just the outermost: a card whose outline touches another edge
        # (wood grain, the table's edge) merges into that shape's outer contour, but its own
        # outline still shows up as an inner one. The raw edges keep thin borders apart; the
        # closed edges bridge small gaps in an outline.
        contours = []
        for edges in (img_edges, img_eroded):
            contours += cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]

        candidates = []
        minArea = 5000

        # Filter for card shape
        for c in contours:
            # Cheap first pass: most contours are specks, and a rotated rect is never larger
            # than the upright bounding box
            _, _, bw, bh = cv2.boundingRect(c)
            if bw * bh < minArea:
                continue

            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            box = np.int32(box)

            if len(box) != 4:
                continue

            (w, h) = rect[1]

            # The photo's own frame can pass every shape check, so skip near-full-image boxes
            if w * h < minArea or w * h > 0.9 * img.shape[0] * img.shape[1]:
                continue

            aspect_ratio = min(w, h) / max(w, h)
            if not (0.5 < aspect_ratio < 0.85):
                continue

            # A card outline with small gaps at the corners traces along the edge line instead of
            # enclosing the card, so its own area is unreliable; its convex hull still fills the
            # rotated rect, while a merged blob of several cards does not.
            hull_area = cv2.contourArea(cv2.convexHull(c))
            rectangularity = hull_area / (w * h)
            if rectangularity < 0.9:
                continue

            candidates.append((w * h, rect, box))

        # One card yields several nested outlines (card edge, inner edge of its border, ...), so
        # keep the largest and drop any candidate centered inside a card already kept
        cards = []
        for _, rect, box in sorted(candidates, key=lambda c: -c[0]):
            if any(cv2.pointPolygonTest(kept.astype(np.float32), rect[0], False) >= 0 for kept, _, _ in cards):
                continue

            cv2.drawContours(img_contours, [box], -1, (0, 0, 255), 6)
            x, y, w, h = cv2.boundingRect(box)
            cv2.rectangle(img_bounds, (x, y), (x + w, y + h), (255, 0, 0), 3)

            cards.append((box, x, y))

        # Straighten Cards, cut from the full-resolution image
        cards = [(box / scale, int(x / scale), int(y / scale)) for box, x, y in cards]
        cards = self.__fix_warp(full, cards)

        return ([img, img_normalized, img_blurred, img_gray, img_edges, img_eroded, img_contours, img_bounds], cards)
    
    def __crop(self, img, box):
        h, w = img.shape[:2]
        x0, y0, x1, y1 = box
        return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]

    # card_img must already be upright with the name legible, so locations come in landscape.
    # Upscaling for OCR is left to RapidOCRProcessor.
    def crop_name(self, card_img, is_location=False):
        return self.__crop(card_img, LOCATION_NAME_BOX if is_location else NAME_BOX)

    def crop_id(self, card_img, is_location=False):
        return self.__crop(card_img, LOCATION_ID_BOX if is_location else ID_BOX)