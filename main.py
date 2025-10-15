import os
from face_recog import load_known_faces, recognize_faces_in_image

KNOWN_DIR = "known_faces"
UNKNOWN_DIR = "unknown_faces"
RESULTS_DIR = "output"

# 确保输出文件夹存在
os.makedirs(RESULTS_DIR, exist_ok=True)

if __name__ == "__main__":
    print("[STEP 1] 加载已知人脸...")
    known_encodings, known_names = load_known_faces(KNOWN_DIR)

    print("[STEP 2] 开始识别未知人脸...")
    for filename in os.listdir(UNKNOWN_DIR):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            unknown_path = os.path.join(UNKNOWN_DIR, filename)
            save_path = os.path.join(RESULTS_DIR, f"result_{filename}")
            print(f"\n[PROCESS] 正在识别：{filename}")
            recognize_faces_in_image(unknown_path, known_encodings, known_names, save_path)

    print("\n✅ 所有识别任务已完成！结果保存在 output/ 文件夹中。")
