from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np

app = FastAPI()

# 🚨 CORS MIDDLEWARE (For Web Connection)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/process-omr/")
async def process_omr(file: UploadFile = File(...), qr_payload: str = Form(...)):
    try:
        # 1. Read Image from Web
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return {"error": "IMAGE_DECODE_FAILED"}

        # 🚨 ENTERPRISE AI: Read QR from Image directly
        # Paper ke top 30% hissay mein QR Code dhoondo (Super Fast)
        h, w, _ = img.shape
        header_roi = img[0:int(h * 0.3), 0:w]
        
        detector = cv2.QRCodeDetector()
        qr_data, _, _ = detector.detectAndDecode(header_roi)
        
        # Agar header mein na milay, toh fallback mein poori image scan karein
        if not qr_data:
            qr_data, _, _ = detector.detectAndDecode(img)

        # Agar server ko image se asal QR mil gaya toh usay use karo, 
        # warna WebUI walay purane default (fallback) ko use karo.
        final_payload = qr_data if qr_data else qr_payload

        # 2. Parse Validated QR Data
        parts = final_payload.split(':')
        if len(parts) != 2:
            return {"error": f"QR Not Detected or Invalid. Payload: {final_payload}"}
            
        total_questions = int(parts[0])
        answer_key = parts[1].upper().replace(",", "").replace(" ", "")

        # 3. OpenCV Processing (Grayscale, Blur, Edges)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 30, 120)

        # 4. Find the OMR Box
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {"error": "ANCHORS_NOT_FOUND"}

        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < 10000:
            return {"error": "ANCHORS_NOT_FOUND"}

        # 5. Extreme Points Math
        pts = largest_contour.reshape(-1, 2)
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)

        tl = pts[np.argmin(s)]
        br = pts[np.argmax(s)]
        tr = pts[np.argmin(diff)]
        bl = pts[np.argmax(diff)]

        # 6. Perspective Transform
        flatW, flatH = 800, 350
        src_pts = np.array([tl, tr, br, bl], dtype="float32")
        dst_pts = np.array([[0, 0], [flatW - 1, 0], [flatW - 1, flatH - 1], [0, flatH - 1]], dtype="float32")

        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(gray, matrix, (flatW, flatH))

        # 7. Otsu Threshold
        _, thresh = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        # 8. Fixed Math Grid
        option_u_ratios = [
            [0.0931, 0.1233, 0.1535, 0.1837],
            [0.3452, 0.3754, 0.4056, 0.4358],
            [0.5973, 0.6275, 0.6577, 0.6879],
            [0.8494, 0.8796, 0.9098, 0.9400]
        ]
        start_v = 0.0977
        step_v = 0.0866
        bubble_radius = 8 

        score = 0
        wrong_qs = []
        unattempted_qs = []

        # 9. Evaluate Bubbles (Up to total_questions strictly)
        for q in range(total_questions):
            col = q // 10
            row = q % 10
            if col >= 4: break

            v = start_v + (row * step_v)
            pixel_counts = []

            for opt_idx in range(4):
                u = option_u_ratios[col][opt_idx]
                cx = int(u * flatW)
                cy = int(v * flatH)

                x0 = max(0, cx - bubble_radius)
                y0 = max(0, cy - bubble_radius)
                w0 = min(flatW - x0, bubble_radius * 2)
                h0 = min(flatH - y0, bubble_radius * 2)

                roi = thresh[y0:y0+h0, x0:x0+w0]
                dark_pixels = cv2.countNonZero(roi)
                pixel_counts.append((opt_idx, dark_pixels))

            pixel_counts.sort(key=lambda x: x[1], reverse=True)
            
            best_opt_idx, best_pixels = pixel_counts[0]
            second_opt_idx, second_pixels = pixel_counts[1]

            correct_ans = answer_key[q] if q < len(answer_key) else "A"

            # THE GAP ALGORITHM
            gap = best_pixels - second_pixels

            if gap > 35:
                selected_opt = chr(65 + best_opt_idx)
                if selected_opt == correct_ans:
                    score += 1
                else:
                    wrong_qs.append(q + 1)
            else:
                if best_pixels < 120:
                    unattempted_qs.append(q + 1)
                else:
                    wrong_qs.append(q + 1)

        # 10. Return True Server Response
        return JSONResponse(content={
            "success": True,
            "total": total_questions,  # Real total from QR
            "score": score,
            "wrong_qs": wrong_qs,
            "unattempted": unattempted_qs
        })

    except Exception as e:
        return JSONResponse(content={"success": False, "error": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)