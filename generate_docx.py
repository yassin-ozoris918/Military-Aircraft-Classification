import numpy as np
import cv2 
import os
from docx import Document
from docx.shared import Inches

base_dir = r"c:\college\4th year\second term\Image processing\Assignments\assignment(4)"
img_path = os.path.join(base_dir, 'image.png')

# Read image as grayscale
img = cv2.imread(img_path, 0)
if img is None:
    print(f"Error: Could not read image at {img_path}")
    exit(1)

# Convert to binary (important!)
_, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

# Create structuring elements
kernel_square = np.ones((3, 3), np.uint8)

''' a) Dilation operation ''' 
dilation = cv2.dilate(binary, kernel_square, iterations=1)

''' b) Erosion operation '''
erosion = cv2.erode(binary, kernel_square, iterations=1)

''' c) Opening '''
opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_square)

''' d) Closing '''
closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_square)

''' e) Hit or Miss '''
binary_01 = binary // 255
kernel_hm = np.array([[0,  1, 0],
                      [1, -1, 1],
                      [0,  1, 0]], dtype=np.int8)
hitmiss = cv2.morphologyEx(binary_01, cv2.MORPH_HITMISS, kernel_hm)
hitmiss_img = (hitmiss * 255).astype(np.uint8)

''' f) Boundary extarction '''
erosion_for_boundary = cv2.erode(binary, kernel_square)
boundary = cv2.subtract(binary, erosion_for_boundary)

''' G) Region filling '''
inv = cv2.bitwise_not(binary)
inv = inv // 255
seed = np.zeros_like(inv)
seed[50, 50] = 1  
kernel = np.ones((3, 3), np.uint8)
prev = np.zeros_like(seed)

while True:
    dilated = cv2.dilate(seed.astype(np.uint8), kernel)
    seed = np.logical_and(dilated, inv).astype(np.uint8)
    if np.array_equal(seed, prev):
        break
    prev = seed.copy()

filled = (seed * 255) + binary
filled_img = filled.astype(np.uint8)

# Create Word Document
doc = Document()
doc.add_heading('Assignment 4 - Outputs', 0)

images = [
    ("Original Image", binary),
    ("Dilation", dilation),
    ("Erosion", erosion),
    ("Opening", opening),
    ("Closing", closing),
    ("Hit or Miss", hitmiss_img),
    ("Boundary Extraction", boundary),
    ("Region Filling", filled_img)
]

for title, image_data in images:
    temp_path = os.path.join(base_dir, f"{title.replace(' ', '_')}_temp.png")
    cv2.imwrite(temp_path, image_data)
    
    doc.add_heading(title, level=1)
    doc.add_picture(temp_path, width=Inches(5.0))
    
    os.remove(temp_path)

out_docx = os.path.join(base_dir, 'assignment4_outputs.docx')
doc.save(out_docx)
print(f"Successfully generated DOCX at: {out_docx}")
