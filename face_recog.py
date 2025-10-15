import os
import face_recognition
from PIL import Image, ImageDraw
from PIL import ImageFont


def load_known_faces(known_dir):
    """加载已知人脸及其名称"""
    known_encodings = []
    known_names = []

    for filename in os.listdir(known_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            path = os.path.join(known_dir, filename)
            image = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_encodings.append(encodings[0])
                name = os.path.splitext(filename)[0]  # 文件名作为人名
                known_names.append(name)
                print(f"[INFO] 已加载已知人脸: {name}")
            else:
                print(f"[WARN] {filename} 未检测到人脸！")

    return known_encodings, known_names


def recognize_faces_in_image(unknown_path, known_encodings, known_names, save_path=None):
    """识别未知图像中的人脸并标注"""
    image = face_recognition.load_image_file(unknown_path)
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # 逐个比对
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        distances = face_recognition.face_distance(known_encodings, face_encoding)

        name = "Unknown"
        if True in matches:
            best_match_index = distances.argmin()
            name = known_names[best_match_index]

        # 画框
        draw.rectangle(((left, top), (right, bottom)), outline=(0, 0, 255), width=3)

        # 选择字体（大小可调）
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        font = ImageFont.truetype(font_path, size=28)

        # 文字位置（避免超出图像边界）
        text_y = bottom + 5 if bottom + 35 < image.shape[0] else top - 35

        # 文字颜色与加粗效果
        text_x = left + 6
        text_color = (255, 255, 0)  # 亮黄色 (R,G,B)
        outline_color = (0, 0, 0)   # 黑色描边增强可读性

        # 先画黑色描边（四个方向）
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            draw.text((text_x + dx, text_y + dy), name, font=font, fill=outline_color)

        # 再画亮黄色文字（加粗）
        draw.text((text_x, text_y), name, font=font, fill=text_color)

    # 保存结果
    if save_path:
        pil_image.save(save_path)
        print(f"[RESULT] 识别结果已保存至: {save_path}")
    else:
        pil_image.show()

    return pil_image
