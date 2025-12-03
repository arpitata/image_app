import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("Simple Image Processing App")

st.write("Upload an image to perform operations")

# Upload
uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded:
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.subheader("Original Image")
    st.image(img, channels="BGR")

    # ➤ BW
    bw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    st.subheader("Black & White")
    st.image(bw, channels="GRAY")

    # ➤ Properties
    h, w, c = img.shape
    st.subheader("Image Properties")
    st.write(f"Height: {h}, Width: {w}, Channels: {c}")

    # ➤ Rotations
    r90 = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    r180 = cv2.rotate(img, cv2.ROTATE_180)
    r270 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    st.subheader("Rotated Images")
    st.image([r90, r180, r270], caption=["90°", "180°", "270°"], channels="BGR")

    # ➤ Mirror
    mirror = cv2.flip(img, 1)
    st.subheader("Mirror Image")
    st.image(mirror, channels="BGR")

    # ➤ Objects (NO ML)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    st.subheader("Object Detection (No Deep Learning)")
    st.write(f"Detected Objects: **{len(contours)}**")

    # ➤ Vertical 50-50
    left = img[:, :w // 2]
    right = img[:, w // 2:]

    st.subheader("Vertical 50-50 Cut")
    st.image([left, right], channels="BGR", caption=["Left", "Right"])

    # ➤ Horizontal 50-50
    top = img[:h // 2, :]
    bottom = img[h // 2:, :]

    st.subheader("Horizontal 50-50 Cut")
    st.image([top, bottom], channels="BGR", caption=["Top", "Bottom"])

    # ➤ Vertical 70-30
    cut = int(w * 0.7)
    p70 = img[:, :cut]
    p30 = img[:, cut:]

    st.subheader("Vertical 70-30 Cut")
    st.image([p70, p30], channels="BGR", caption=["70%", "30%"])

    # ➤ 10 Grids (2x5)
    gh = h // 2
    gw = w // 5

    st.subheader("2x5 Grid (10 Parts)")
    grid_imgs = []

    for i in range(2):
        for j in range(5):
            grid = img[i * gh:(i + 1) * gh, j * gw:(j + 1) * gw]
            grid_imgs.append(grid)

    st.image(grid_imgs, channels="BGR")

    # ➤ Edge detection (Canny — no ML)
    edges = cv2.Canny(gray, 100, 200)
    st.subheader("Edges (Object Boundaries)")
    st.image(edges, channels="GRAY")
