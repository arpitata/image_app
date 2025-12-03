import streamlit as st
import cv2
import numpy as np

st.title("Simple Image Processing App")
st.write("Upload an image to perform operations")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    # Read uploaded file into OpenCV image (BGR)
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        st.error("Could not read the uploaded image.")
    else:
        # Convert to RGB for display in Streamlit
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        st.subheader("Original Image")
        st.image(img_rgb, use_column_width=True)

        # Black & White
        bw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        st.subheader("Black & White")
        st.image(bw, channels="GRAY", use_column_width=True)

        # Properties
        h, w = bw.shape[:2]
        c = img.shape[2] if img.ndim == 3 else 1
        st.subheader("Image Properties")
        st.write(f"Height: {h}, Width: {w}, Channels: {c}")

        # Rotations
        r90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        r180 = cv2.rotate(img, cv2.ROTATE_180)
        r270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotations = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in (r90, r180, r270)]
        st.subheader("Rotated Images")
        st.image(rotations, caption=["90°", "180°", "270°"], use_column_width=True)

        # Mirror
        mirror = cv2.flip(img, 1)
        st.subheader("Mirror Image")
        st.image(cv2.cvtColor(mirror, cv2.COLOR_BGR2RGB), use_column_width=True)

        # Object detection (no ML) using simple threshold + contours
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        contours_info = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours_info) == 3:
            _, contours, _ = contours_info
        else:
            contours, _ = contours_info
        st.subheader("Object Detection (No Deep Learning)")
        st.write(f"Detected Objects: **{len(contours)}**")

        # Vertical 50-50
        left = img[:, : w // 2]
        right = img[:, w // 2 :]
        st.subheader("Vertical 50-50 Cut")
        st.image([cv2.cvtColor(left, cv2.COLOR_BGR2RGB), cv2.cvtColor(right, cv2.COLOR_BGR2RGB)],
                 caption=["Left", "Right"], use_column_width=True)

        # Horizontal 50-50
        top = img[: h // 2, :]
        bottom = img[h // 2 :, :]
        st.subheader("Horizontal 50-50 Cut")
        st.image([cv2.cvtColor(top, cv2.COLOR_BGR2RGB), cv2.cvtColor(bottom, cv2.COLOR_BGR2RGB)],
                 caption=["Top", "Bottom"], use_column_width=True)

        # Vertical 70-30
        cut = int(w * 0.7)
        p70 = img[:, :cut]
        p30 = img[:, cut:]
        st.subheader("Vertical 70-30 Cut")
        st.image([cv2.cvtColor(p70, cv2.COLOR_BGR2RGB), cv2.cvtColor(p30, cv2.COLOR_BGR2RGB)],
                 caption=["70%", "30%"], use_column_width=True)
