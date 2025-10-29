import os
import shutil
import random

lfw_root = "./data/lfw_home/lfw_funneled"  # LFW 解压后的路径
output_known = "./known_faces"
output_unknown = "./unknown_faces"

os.makedirs(output_known, exist_ok=True)
os.makedirs(output_unknown, exist_ok=True)

for person in os.listdir(lfw_root):
    person_dir = os.path.join(lfw_root, person)
    if not os.path.isdir(person_dir):
        continue

    images = [img for img in os.listdir(person_dir) if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(images) < 2:
        continue  # 少于2张的不参与测试

    random.shuffle(images)

    # 取第一张作为 known，其余作为 unknown
    known_path = os.path.join(output_known, person)
    unknown_path = os.path.join(output_unknown, person)
    os.makedirs(known_path, exist_ok=True)
    os.makedirs(unknown_path, exist_ok=True)

    shutil.copy(os.path.join(person_dir, images[0]), known_path)
    for img in images[1:]:
        shutil.copy(os.path.join(person_dir, img), unknown_path)

print("✅ 已将 LFW 数据集划分为 known_faces 与 unknown_faces（每人1张已知图）")

