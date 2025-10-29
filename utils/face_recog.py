import os
import face_recognition
from PIL import Image, ImageDraw
from PIL import ImageFont
import pickle
import numpy as np

def save_to_pkl(obj, filename):
    """
    将任意Python对象保存为pkl文件

    参数：
        obj: 要保存的对象（如列表、字典、numpy数组等）
        filename: 保存的文件名（建议以 .pkl 结尾）
    """
    with open(filename, 'wb') as f:
        pickle.dump(obj, f)
    print(f"✅ 对象已保存到 {filename}")


def load_from_pkl(filename):
    """
    从pkl文件加载对象

    参数：
        filename: pkl文件路径
    返回：
        保存的对象
    """
    with open(filename, 'rb') as f:
        obj = pickle.load(f)
    print(f"✅ 已从 {filename} 加载对象")
    return obj


def load_known_faces(known_dir):
    """
    加载已知人脸及其名称
    参数：
        known_dir: 已知人脸主目录，每个子文件夹名为人名，里面包含一张该人的已知图片
    返回：
        known_encodings: list, 每个人的128维人脸向量
        known_names: list, 每个人名
    """
    known_encodings = []
    known_names = []

    # 遍历每个人的子文件夹
    for person_name in os.listdir(known_dir):
        person_dir = os.path.join(known_dir, person_name)
        if not os.path.isdir(person_dir):
            continue  # 跳过非文件夹

        # 假设每个文件夹里只有一张已知图片，取第一张
        for filename in os.listdir(person_dir):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(person_dir, filename)
                image = face_recognition.load_image_file(path)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    known_encodings.append(encodings[0])
                    known_names.append(person_name)
                    print(f"[INFO] 已加载已知人脸: {person_name}")
                else:
                    print(f"[WARN] {filename} 在 {person_name} 文件夹中未检测到人脸！")
                break  # 只读取第一张图片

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

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 确保目录存在
            pil_image.save(save_path)
            print(f"[RESULT] 识别结果已保存至: {save_path}")
        else:
            pil_image.show()

    return pil_image


def recognize_faces_in_image_for_accuracy(unknown_path, known_encodings, known_names):
    """
    类似 recognize_faces_in_image，但只返回识别出的名字列表，不保存图片
    """
    try:
        image = face_recognition.load_image_file(unknown_path)
    except Exception as e:
        print(f"[WARN] 无法读取图片: {unknown_path}, 已跳过")
        return []

    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    predicted_names = []
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        distances = face_recognition.face_distance(known_encodings, face_encoding)
        name = "Unknown"
        if True in matches:
            best_match_index = np.argmin(distances)
            name = known_names[best_match_index]
        predicted_names.append(name)

    return predicted_names


def calculate_accuracy_on_folder(unknown_dir, known_encodings, known_names):
    """
    遍历 unknown_faces 子文件夹，计算识别准确率
    unknown_dir: unknown_faces 主目录
    known_encodings, known_names: 已知人脸向量和对应人名
    """
    total_images = 0
    correct_images = 0

    for person_name in os.listdir(unknown_dir):
        person_dir = os.path.join(unknown_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        for img_name in os.listdir(person_dir):
            if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
                continue

            img_path = os.path.join(person_dir, img_name)
            predicted_names = recognize_faces_in_image_for_accuracy(img_path, known_encodings, known_names)

            total_images += 1
            # 只要预测结果中至少出现了正确人名，就认为这张图片预测正确
            if person_name in predicted_names:
                correct_images += 1

            print(f"[INFO] {img_name}: 预测 {predicted_names}, 实际 {person_name}")

    accuracy = correct_images / total_images if total_images > 0 else 0
    print(f"\n✅ 总图片数: {total_images}, 正确识别数: {correct_images}, 准确率: {accuracy:.2%}")
    return accuracy